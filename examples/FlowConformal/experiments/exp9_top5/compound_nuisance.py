"""Compound-nuisance robustness: the mid-dimensional regime.

Hypothesis under test. CB's convex surrogate is near-optimal when the
output cloud is a unimodal ellipsoid (measured: full-dim norm balls,
sigma 0.005-0.06) and loose when the cloud is a curved low-dim
manifold (measured: 4-dim affine orbit, sigma 0.7-1.6). Low-dim
families, however, are exactly what dense grids and DIRECT-style
Lipschitz global optimisation (GeoRobust) already solve at ResNet-50
scale. The unoccupied middle is ~10-20 nuisance parameters:

  * too many for dense grids / global Lipschitz optimisation
    (both exponential in parameter dimension),
  * far too few for concentration to convexify a 1000-dim logit cloud
    (an 11-manifold is nowhere near filling it),
  * and jointly realistic: pose, lighting, colour balance and gain
    vary TOGETHER in deployment, not one at a time.

theta in R^11, all differentiable, all "imperceptible nuisance" sized:
  0 rot(deg) 1 scale 2 tx 3 ty            (geometric, as exp9)
  4 brightness (additive)  5 contrast     6 gamma
  7 saturation             8,9,10 per-channel gain (R,G,B)

Applied in RAW pixel space [0,1] (ResNet50PixelSpace normalises
internally), geometric first then photometric, clamped to [0,1].

Screen reports, per (image, scale-factor) cell:
  sigma_med / n_bad_sigma  — CB's box verdict at its own inflation
  attack_min_margin        — PGD in 11-dim theta + random search
  ours_q001                — 0.1% quantile of sampled top-5 margin
  window                   — CB fails AND attack clean AND q001 > 0

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.compound_nuisance \
      [--n-images 8] [--scales 0.5,1,2] [--n-samples 2000]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, _CROP, ResNet50PixelSpace, load_manifest,
    load_network, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    top5_margin,
)
from examples.FlowConformal.experiments.exp9_top5.linf_top5_screen import (
    _mini_cb_sigma,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47

# half-widths at scale factor 1.0 (nuisance-sized, pre-registered)
_HALF = np.array([5.0,      # rot deg
                  0.02,     # scale (fraction)
                  0.02, 0.02,   # tx, ty (fraction)
                  0.02,     # brightness (additive, [0,1] space)
                  0.03,     # contrast
                  0.03,     # gamma
                  0.05,     # saturation
                  0.02, 0.02, 0.02])   # channel gains
_CENTER = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

_FIELDS = ['image', 'true_class', 'clean_top5_margin', 'scale_factor',
           'n_bad_sigma0', 'sigma_med', 'n_bad_sigma', 'cb_fails',
           'sample_min_margin', 'ours_q001', 'attack_min_margin',
           'attack_sat', 'window', 'wall_s']


def param_box(scale_factor: float):
    h = _HALF * scale_factor
    return _CENTER - h, _CENTER + h


class CompoundNuisanceNet(nn.Module):
    """theta (B, 11) -> ResNet-50 logits of the nuisance-transformed image."""

    def __init__(self, image_flat: np.ndarray, variant: str = 'vanilla'):
        super().__init__()
        base = ResNet50PixelSpace(variant)
        self.net = base.net
        self.register_buffer('mean', base.mean)
        self.register_buffer('std', base.std)
        img = torch.as_tensor(image_flat, dtype=torch.float32
                              ).reshape(1, 3, _CROP, _CROP)
        self.register_buffer('img', img)
        self.register_buffer('lum', torch.tensor([0.299, 0.587, 0.114]
                                                 ).view(1, 3, 1, 1))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        B = theta.shape[0]
        rot = theta[:, 0] * torch.pi / 180.0
        sc, tx, ty = theta[:, 1], theta[:, 2], theta[:, 3]
        cos, sin = torch.cos(rot), torch.sin(rot)
        inv = 1.0 / sc
        m = torch.zeros(B, 2, 3, device=theta.device, dtype=theta.dtype)
        m[:, 0, 0] = cos * inv
        m[:, 0, 1] = sin * inv
        m[:, 1, 0] = -sin * inv
        m[:, 1, 1] = cos * inv
        m[:, 0, 2] = -(cos * inv * tx + sin * inv * ty) * 2
        m[:, 1, 2] = -(-sin * inv * tx + cos * inv * ty) * 2
        grid = F.affine_grid(m, (B, 3, _CROP, _CROP), align_corners=False)
        x = F.grid_sample(self.img.expand(B, -1, -1, -1), grid,
                          mode='bilinear', padding_mode='zeros',
                          align_corners=False)

        b = theta[:, 4].view(B, 1, 1, 1)
        con = theta[:, 5].view(B, 1, 1, 1)
        gam = theta[:, 6].view(B, 1, 1, 1)
        sat = theta[:, 7].view(B, 1, 1, 1)
        gain = theta[:, 8:11].view(B, 3, 1, 1)

        x = x + b
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mu) * con + mu
        x = x.clamp(1e-4, 1.0) ** gam
        grey = (x * self.lum).sum(dim=1, keepdim=True)
        x = grey + (x - grey) * sat
        x = (x * gain).clamp(0.0, 1.0)

        return self.net((x - self.mean) / self.std)


def _attack(net, lb, ub, c, steps=60, restarts=6, n_rand=4000):
    lb_t = torch.as_tensor(lb, dtype=torch.float32, device='cuda')
    ub_t = torch.as_tensor(ub, dtype=torch.float32, device='cuda')
    best = float('inf')
    g0 = torch.Generator(device='cuda').manual_seed(_SEED)
    with torch.no_grad():
        for s in range(0, n_rand, 256):
            n = min(256, n_rand - s)
            th = lb_t + (ub_t - lb_t) * torch.rand((n, 11), generator=g0,
                                                   device='cuda')
            best = min(best, float(top5_margin(net(th), c).min()))
    if best <= 0:
        return best
    lr = (ub_t - lb_t) / 8.0
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(_SEED + r)
        th = lb_t + (ub_t - lb_t) * torch.rand((8, 11), generator=g,
                                               device='cuda')
        th = th.detach().requires_grad_(True)
        for _ in range(steps):
            m = top5_margin(net(th.clamp(lb_t, ub_t)), c).min()
            grad = torch.autograd.grad(m, th)[0]
            with torch.no_grad():
                th -= lr * grad.sign()
                th.clamp_(lb_t, ub_t)
        with torch.no_grad():
            best = min(best, float(top5_margin(
                net(th.clamp(lb_t, ub_t)), c).min()))
        if best <= 0:
            break
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=8)
    p.add_argument('--scales', type=str, default='0.5,1,2')
    p.add_argument('--n-samples', type=int, default=2000)
    p.add_argument('--model-variant', type=str, default='vanilla')
    p.add_argument('--out', type=str, default='compound_nuisance_screen.csv')
    args = p.parse_args()
    scales = [float(s) for s in args.scales.split(',')]

    man = load_manifest(args.model_variant)
    recs = [man['images'][i] for i in man['permutation']
            if man['images'][i]['correct']]
    net0 = load_network(args.model_variant).cuda().eval()
    scored = []
    with torch.no_grad():
        for rec in recs[:200]:
            x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
            y = net0(torch.as_tensor(x0, device='cuda').unsqueeze(0))
            m5 = float(top5_margin(y, rec['class_idx'])[0])
            if m5 > 0:
                scored.append((m5, rec, x0))
    scored.sort(key=lambda t: t[0])
    idxs = np.linspace(0, len(scored) - 1, args.n_images).astype(int)
    chosen = [scored[i] for i in idxs]
    del net0
    torch.cuda.empty_cache()
    print(f'{len(scored)} eligible; margins {chosen[0][0]:.2f} .. '
          f'{chosen[-1][0]:.2f}', flush=True)

    _OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(_SEED)
    with open(_OUT / args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for m5, rec, x0 in chosen:
            c = rec['class_idx']
            net = CompoundNuisanceNet(x0, args.model_variant).cuda().eval()
            for sf in scales:
                t0 = time.time()
                lb, ub = param_box(sf)
                th = rng.uniform(lb, ub, size=(args.n_samples, 11)
                                 ).astype(np.float32)
                Y = []
                with torch.no_grad():
                    for s in range(0, len(th), 128):
                        Y.append(net(torch.as_tensor(
                            th[s:s + 128], device='cuda')).cpu())
                Y = torch.cat(Y)
                marg = top5_margin(Y, c).numpy()
                Yn = Y.numpy().astype(np.float64)
                lo, hi = Yn.min(axis=0), Yn.max(axis=0)
                n_bad0 = int((np.delete(hi, c) >= lo[c]).sum())
                sig = _mini_cb_sigma(Yn)
                if sig is None:
                    n_bad_s, sig_med = -1, float('nan')
                else:
                    n_bad_s = int(((np.delete(hi, c) + np.delete(sig, c))
                                   >= (lo[c] - sig[c])).sum())
                    sig_med = float(np.median(sig))
                atk = _attack(net, lb, ub, c)
                q001 = float(np.quantile(marg, 0.001))
                cb_fails = n_bad_s > 4
                window = bool(cb_fails and atk > 0 and q001 > 0)
                w.writerow({
                    'image': rec['file'], 'true_class': c,
                    'clean_top5_margin': f'{m5:.3f}',
                    'scale_factor': sf, 'n_bad_sigma0': n_bad0,
                    'sigma_med': f'{sig_med:.4f}', 'n_bad_sigma': n_bad_s,
                    'cb_fails': str(cb_fails),
                    'sample_min_margin': f'{marg.min():.3f}',
                    'ours_q001': f'{q001:.3f}',
                    'attack_min_margin': f'{atk:.3f}',
                    'attack_sat': str(atk <= 0), 'window': str(window),
                    'wall_s': f'{time.time() - t0:.1f}'})
                f.flush()
                print(f"{rec['file'][:24]:24s} m5={m5:5.2f} sf={sf}: "
                      f"nbad0={n_bad0:3d} sig={sig_med:5.2f} "
                      f"nbadS={n_bad_s:3d} atk={atk:7.3f} q001={q001:6.3f} "
                      f"{'WINDOW' if window else ''}", flush=True)
            del net
            torch.cuda.empty_cache()
    print(f"wrote {_OUT / args.out}")


if __name__ == '__main__':
    main()
