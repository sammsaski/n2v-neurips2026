"""CERTIFIED 2-arm segmentation run (Sam-approved, Jul 29).

25 CamVid test images (seeded selection from the same test split the
CB paper evaluates on) x 2 arms:
  darkening    their adversary at their 1% operating point (r'=6912
               bright pixels frozen per image, e=5/255) — parity arm
  photometric  global photometric at sf=2 — gap arm (no metric change)

Per (image, arm) cell, on the 96-point interior lattice (>=4px from a
clean class boundary), all fixed-frame (neither arm warps):

  OURS  one calibration per cell at the paper operating point
        (base flow, n_train=10k, m=8000, alpha=1e-3, joint 0.996) on
        the lattice rep via a LatticeHead wrapper; per-pixel verdicts
        by callable-phi bounded AMLS (phi_j = pixel-j argmax margin),
        grouped-then-individual: one chain on the group-min phi
        certifies the whole group (union, conservative); groups that
        detect fall back to per-pixel chains. Pre-registered
        abstention: certify only if in-ball phi >= 0.15.
  CB    their protocol on the same rep: t=m/2=4000 hull vertices,
        m=8000 calibration, PCA-32 + hull + per-dim conformal
        inflation (confidence 0.997); per-pixel Algorithm-2 verdicts.
  ATTACK random 4k theta + PGD 6x60 on the min-pixel margin; a pixel
        whose margin goes <=0 under any validated theta is SAT for
        every method.
  AUDIT 20k fresh draws -> per-pixel violation fraction vs the 1.1e-3
        budget for every pixel we certify.

Usage:
  python -m examples.FlowConformal.experiments.exp11_seg.main_run \
      [--n-images 25] [--start-idx 0]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from examples.FlowConformal.experiments.exp11_seg._camvid import (
    CamVidNuisanceNet, family_box, find_test_images, load_bisenet,
    load_image,
)
from examples.FlowConformal.experiments.exp11_seg.pilot import (
    boundary_distance, lattice_coords,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
R_DARK_PX = 6912
_PHI_ABSTAIN = 0.15
_MASS_BUDGET = 1.1e-3
_N_AUDIT = 20_000
_ARMS = [('darkening', 1.0), ('photometric', 2.0)]
_GROUPS = 6

_FIELDS = ['image', 'arm', 'pixel', 'clean_label', 'clean_margin',
           'ours_verdict', 'final_phi', 'cb_verdict',
           'sample_min_margin', 'attack_sat',
           'audit_n_viol', 'audit_frac', 'audit_mass_ok',
           'q', 'coverage', 'sigma_med', 'error']


class LatticeHead(nn.Module):
    """theta -> (B, 12*P) lattice logit vector."""

    def __init__(self, wrap, pix):
        super().__init__()
        self.wrap = wrap
        self.register_buffer('py', torch.tensor([p[0] for p in pix]))
        self.register_buffer('px', torch.tensor([p[1] for p in pix]))

    def forward(self, theta):
        out = self.wrap(theta)                    # (B, 12, H, W)
        v = out[:, :, self.py, self.px]           # (B, 12, P)
        return v.permute(0, 2, 1).reshape(theta.shape[0], -1)


def pixel_margin_fn(clean_lab):
    """Callable phi factory: phi_j(Y (B, 12P)) = margin of pixel j."""
    def phi(j):
        lab = clean_lab[j]
        def f(Y):
            v = Y.view(Y.shape[0], -1, 12)[:, j, :]
            comp = torch.cat([v[:, :lab], v[:, lab + 1:]], dim=1)
            return v[:, lab] - comp.max(dim=1).values
        return f
    return phi


def cb_their_protocol(Y_tr, Y_ca, clean_lab, pix_cols):
    """CB at their operating point: hull on t=m/2 vertices, m=8000
    calibration, per-pixel Algorithm 2."""
    from n2v.probabilistic.conformal import conformal_inference
    from n2v.probabilistic.dimensionality.deflation_pca import DeflationPCA
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )
    pca = DeflationPCA(n_components=32, verbose=False)
    Z_tr = pca.fit_transform(Y_tr)
    surr = BatchedClippingBlockSurrogate(batch_size=1000, verbose=False,
                                         n_workers=32)
    surr.fit(Z_tr)
    P_ca = pca.inverse_transform(surr.predict(pca.transform(Y_ca)))
    P_tr = pca.inverse_transform(surr.predict(Z_tr))
    g = conformal_inference(training_errors=Y_tr - P_tr,
                            calibration_errors=Y_ca - P_ca,
                            m=len(Y_ca), ell=len(Y_ca) - 1, epsilon=0.001)
    sigma = np.asarray(g.inflation).flatten()
    D = pca.inverse_transform(Z_tr)
    lo, hi = D.min(axis=0) - sigma, D.max(axis=0) + sigma
    verdicts = []
    for p, cols in enumerate(pix_cols):
        l_lo, l_hi = lo[cols], hi[cols]
        lstar = int(np.argmax(l_lo))
        if l_lo[lstar] <= np.delete(l_hi, lstar).max():
            verdicts.append('UNKNOWN')
        elif lstar == clean_lab[p]:
            verdicts.append('ROBUST')
        else:
            verdicts.append('NONROBUST')
    return verdicts, float(np.median(sigma))


def ours_lane(head, lb, ub, clean_lab, n_pix):
    """Calibrate once, then grouped-then-individual per-pixel AMLS."""
    from n2v.probabilistic.flow.amls_bounded import (
        amls_bounded_estimate_phi_mass,
    )
    from n2v.probabilistic.verify_flow import _calibrate_flow_for_spec
    from n2v.sets.halfspace import HalfSpace

    dim = 12 * n_pix
    dummy = [{'dim': dim, 'Hg': [HalfSpace(
        np.eye(1, dim), np.zeros((1, 1)))]}]
    calib = _calibrate_flow_for_spec(
        head, np.asarray(lb, dtype=np.float64),
        np.asarray(ub, dtype=np.float64), dummy,
        alpha=0.001, m=8000, ell=7999, n_train=10_000,
        flow_epochs=2_000, flow_config='base', seed=_SEED,
        forward_batch_size=8,
    )
    flow, q = calib['flow'], calib['q']
    mean = calib['y_mean'].detach().clone()
    std = calib['y_std'].detach().clone()
    mk = pixel_margin_fn(clean_lab)

    def phi_w(j):
        f = mk(j)
        def g(y_w):
            return f(y_w * std.to(y_w.device) + mean.to(y_w.device))
        return g

    kw = dict(q=q, n_samples_per_level=2_000, quantile=0.1,
              max_levels=30, n_mcmc_steps=10, mcmc_step_size=0.3,
              beta=0.001, seed=_SEED)

    verdicts = [None] * n_pix
    phis = [None] * n_pix
    groups = np.array_split(np.arange(n_pix), _GROUPS)
    for grp in groups:
        grp = list(grp)
        fns = [phi_w(j) for j in grp]
        def phi_min(y_w, fns=fns):
            return torch.stack([f(y_w) for f in fns], 1).min(1).values
        r = amls_bounded_estimate_phi_mass(
            flow, phi_min, calib['output_dim'], **kw)
        if (not r.detected_unsafe) and r.pi_upper <= 0.001 \
                and r.final_phi >= _PHI_ABSTAIN:
            for j in grp:
                verdicts[j] = 'UNSAT'
                phis[j] = r.final_phi
        else:
            for j in grp:
                rj = amls_bounded_estimate_phi_mass(
                    flow, phi_w(j), calib['output_dim'], **kw)
                ok = (not rj.detected_unsafe) and rj.pi_upper <= 0.001
                thin = ok and rj.final_phi < _PHI_ABSTAIN
                verdicts[j] = ('ABSTAIN' if thin else
                               'UNSAT' if ok else
                               'SAT_WITNESS' if rj.detected_unsafe
                               else 'UNKNOWN')
                phis[j] = rj.final_phi
    return verdicts, phis, calib


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=25)
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--out', type=str, default='main2arm.csv')
    args = p.parse_args()

    _OUT.mkdir(parents=True, exist_ok=True)
    net = load_bisenet().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    imgs = find_test_images(200)
    rng_sel = np.random.default_rng(_SEED)
    sel = sorted(rng_sel.choice(len(imgs), size=min(args.n_images,
                                                    len(imgs)),
                                replace=False))
    imgs = [imgs[i] for i in sel]
    lat = lattice_coords()

    out_csv = _OUT / args.out
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new:
        w.writeheader()
        f.flush()

    rng = np.random.default_rng(_SEED + 99)
    for idx, ipath in enumerate(imgs):
        if idx < args.start_idx:
            continue
        x0 = load_image(ipath)
        x0_t = torch.as_tensor(x0).unsqueeze(0).cuda()
        with torch.no_grad():
            clean = net((x0_t - mean) / std_t)[0]
        clean_am = clean.argmax(0).cpu().numpy()
        bdist = boundary_distance(clean_am)
        pix = [(y, x) for (y, x) in lat if bdist[y, x] >= 4.0]
        clean_lab = [int(clean_am[y, x]) for (y, x) in pix]
        pix_cols = [list(range(12 * i, 12 * (i + 1)))
                    for i in range(len(pix))]
        clean_marg = []
        for j, (y, x) in enumerate(pix):
            v = clean[:, y, x]
            lab = clean_lab[j]
            comp = torch.cat([v[:lab], v[lab + 1:]])
            clean_marg.append(float(v[lab] - comp.max()))

        for arm, sf in _ARMS:
            t0 = time.time()
            err = ''
            try:
                wrap = CamVidNuisanceNet(net, x0, arm,
                                         r_dark=3 * R_DARK_PX
                                         ).cuda().eval()
                lb, ub = family_box(arm, sf, r_dark=3 * wrap.n_dark_px
                                    if arm == 'darkening' else 48)
                head = LatticeHead(wrap, pix).cuda().eval()

                ours_v, phis, calib = ours_lane(head, lb, ub, clean_lab,
                                                len(pix))

                th_tr = rng.uniform(lb, ub, size=(4000, len(lb))
                                    ).astype(np.float32)
                th_ca = rng.uniform(lb, ub, size=(8000, len(lb))
                                    ).astype(np.float32)
                def fwd(th):
                    out = np.empty((len(th), 12 * len(pix)), np.float64)
                    with torch.no_grad():
                        for s in range(0, len(th), 8):
                            tb = torch.as_tensor(th[s:s + 8],
                                                 device='cuda')
                            out[s:s + 8] = head(tb).cpu().numpy()
                    return out
                cb_v, sig = cb_their_protocol(fwd(th_tr), fwd(th_ca),
                                              clean_lab, pix_cols)

                # attack + audit in one sampled sweep + PGD
                th_au = rng.uniform(lb, ub, size=(_N_AUDIT, len(lb))
                                    ).astype(np.float32)
                mins = np.full(len(pix), np.inf)
                viol = np.zeros(len(pix), dtype=int)
                with torch.no_grad():
                    for s in range(0, _N_AUDIT, 8):
                        tb = torch.as_tensor(th_au[s:s + 8],
                                             device='cuda')
                        Y = head(tb).view(-1, len(pix), 12)
                        lab = torch.tensor(clean_lab, device='cuda')
                        vlab = Y.gather(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1))[:, :, 0]
                        Ym = Y.clone()
                        Ym.scatter_(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1), -1e9)
                        m = (vlab - Ym.max(dim=2).values).cpu().numpy()
                        mins = np.minimum(mins, m.min(axis=0))
                        viol += (m <= 0).sum(axis=0)
                # PGD on the min-pixel margin
                lb_t = torch.as_tensor(lb, dtype=torch.float32,
                                       device='cuda')
                ub_t = torch.as_tensor(ub, dtype=torch.float32,
                                       device='cuda')
                lr = (ub_t - lb_t) / 8.0
                for rs in range(6):
                    g = torch.Generator(device='cuda').manual_seed(
                        _SEED + rs)
                    th = lb_t + (ub_t - lb_t) * torch.rand(
                        (4, len(lb)), generator=g, device='cuda')
                    th = th.detach().requires_grad_(True)
                    for _ in range(60):
                        Y = head(th.clamp(lb_t, ub_t)).view(
                            -1, len(pix), 12)
                        lab = torch.tensor(clean_lab, device='cuda')
                        vlab = Y.gather(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1))[:, :, 0]
                        Ym = Y.clone()
                        Ym.scatter_(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1), -1e9)
                        m = (vlab - Ym.max(dim=2).values).min()
                        gr = torch.autograd.grad(m, th)[0]
                        with torch.no_grad():
                            th -= lr * gr.sign()
                            th.clamp_(lb_t, ub_t)
                    with torch.no_grad():
                        Y = head(th).view(-1, len(pix), 12)
                        vlab = Y.gather(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1))[:, :, 0]
                        Ym = Y.clone()
                        Ym.scatter_(2, lab.view(1, -1, 1).expand(
                            Y.shape[0], -1, 1), -1e9)
                        m = (vlab - Ym.max(dim=2).values
                             ).min(dim=0).values.cpu().numpy()
                        mins = np.minimum(mins, m)

                frac = viol / _N_AUDIT
                from scipy.stats import beta as bd
                for j in range(len(pix)):
                    lo95 = 0.0 if viol[j] == 0 else float(
                        bd.ppf(0.025, viol[j], _N_AUDIT - viol[j] + 1))
                    w.writerow({
                        'image': ipath.name, 'arm': arm, 'pixel': j,
                        'clean_label': clean_lab[j],
                        'clean_margin': f'{clean_marg[j]:.3f}',
                        'ours_verdict': ours_v[j],
                        'final_phi': f'{phis[j]:.4f}'
                        if phis[j] is not None else '',
                        'cb_verdict': cb_v[j],
                        'sample_min_margin': f'{mins[j]:.4f}',
                        'attack_sat': str(mins[j] <= 0),
                        'audit_n_viol': int(viol[j]),
                        'audit_frac': f'{frac[j]:.2e}',
                        'audit_mass_ok': str(lo95 <= _MASS_BUDGET)
                        if ours_v[j] == 'UNSAT' else '',
                        'q': f"{calib['q']:.4f}",
                        'coverage': f"{calib['coverage_empirical']:.4f}",
                        'sigma_med': f'{sig:.4f}', 'error': '',
                    })
                f.flush()
                n_unsat = sum(v == 'UNSAT' for v in ours_v)
                n_cb = sum(v == 'ROBUST' for v in cb_v)
                n_sat = int((mins <= 0).sum())
                print(f"[{idx + 1}/{len(imgs)}] {ipath.name[:18]:18s} "
                      f"{arm:12s}: ours {n_unsat}/{len(pix)} "
                      f"CB {n_cb}/{len(pix)} atkSAT {n_sat} "
                      f"sig={sig:.2f} ({time.time() - t0:.0f}s)",
                      flush=True)
                del wrap, head
                torch.cuda.empty_cache()
            except Exception as e:
                w.writerow({k: '' for k in _FIELDS} | {
                    'image': ipath.name, 'arm': arm, 'pixel': -1,
                    'error': f'{type(e).__name__}: {e}'})
                f.flush()
                print(f"[{idx + 1}] {ipath.name} {arm}: ERROR "
                      f"{type(e).__name__}: {e}", flush=True)
    f.close()
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
