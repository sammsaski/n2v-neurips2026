"""DETR miss-detection (suppression) screen — DETR-SCREEN.md, amended.

Property (precedent: VNN-COMP yolo_2023, quoted verbatim in the plan):
the K queries that confidently detect the target object on the clean
image are ALL suppressed below s_thr — an AND of K rows, non-convex
safe complement, avoidance spec (no relaxation of top-1).

Amendments over the plan file (lessons from the v2 fiasco):
  * ATTACK LANE: per (image, eps) a PGD suppression attack (minimize
    the max of the K scores); an instance only counts toward the gap
    rate if the attack FAILS. Random-sample SAT checks are not
    falsification.
  * gap rate computed over the attack-surviving pool.

Per (image, eps) this logs: q (ALWAYS printed), sample-SAT,
attack-SAT, the mechanism LP optimum s* (and s* at q=0), witness
support size, witness sparsity ratio, mode count, GAP flag.

Usage:
  python -m examples.FlowConformal.experiments.exp8_detr.detr_screen \
      [--n-images 20] [--eps 1,2,4,8] [--n-samples 200] [--k 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linprog

_OUT = Path(__file__).resolve().parent / 'outputs'
_COCO = Path.home() / 'v/data/rebuttal_assets/coco_val2017'
_SEED = 47
_IMG = 640                       # fixed square input, pre-registered
_MEAN = (0.485, 0.456, 0.406)    # DETR/ImageNet normalization
_STD = (0.229, 0.224, 0.225)
_CONF_CLEAN = 0.80               # confident clean detection gate
_S_THR = 0.50                    # suppression threshold, pre-registered

_FIELDS = ['image', 'eps', 'target_class', 'K', 'clean_margin', 'q',
           'sample_sat', 'attack_sat', 's_star', 's_star_q0',
           'witness_support', 'sparsity_ratio', 'n_modes', 'gap',
           'wall_s', 'error']


class DetrProbe(torch.nn.Module):
    """Flat [0,1] pixels (3*640*640) -> K target-class query scores."""

    def __init__(self, model, query_idx, class_idx):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(_STD).view(1, 3, 1, 1))
        self.query_idx = list(query_idx)
        self.class_idx = int(class_idx)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.reshape(x.shape[0], 3, _IMG, _IMG)
        x = (x - self.mean) / self.std
        out = self.model(pixel_values=x)
        probs = out.logits.softmax(-1)             # (B, 100, 92)
        return probs[:, self.query_idx, self.class_idx]  # (B, K)


def load_image(path):
    from PIL import Image
    im = Image.open(path).convert('RGB').resize((_IMG, _IMG))
    return (np.asarray(im, dtype=np.float32) / 255.0
            ).transpose(2, 0, 1).reshape(-1)


def hull_linf_distance(Z_train, p):
    """L-inf distance of point p to conv(Z_train) (CB's score), K-dim LP.
    min t  s.t. -t <= (Z^T lam - p)_i <= t, sum lam = 1, lam >= 0."""
    n, K = Z_train.shape
    # vars: [lam (n), t]
    c = np.zeros(n + 1); c[-1] = 1.0
    A_ub, b_ub = [], []
    for i in range(K):
        row = np.zeros(n + 1); row[:n] = Z_train[:, i]; row[-1] = -1.0
        A_ub.append(row); b_ub.append(p[i])          #  Z lam - t <= p
        row2 = np.zeros(n + 1); row2[:n] = -Z_train[:, i]; row2[-1] = -1.0
        A_ub.append(row2); b_ub.append(-p[i])        # -Z lam - t <= -p
    A_eq = np.zeros((1, n + 1)); A_eq[0, :n] = 1.0
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=A_eq, b_eq=[1.0],
                bounds=[(0, None)] * n + [(0, None)], method='highs')
    return float(r.x[-1]) if r.status == 0 else np.inf


def mechanism_lp(Z_train, q, thr):
    """max s  s.t. (Z^T lam)_i + e_i + s <= thr  (all i),
    sum lam = 1, lam >= 0, |e_i| <= q. Returns (s*, lam)."""
    n, K = Z_train.shape
    # vars: [lam (n), e (K), s]
    c = np.zeros(n + K + 1); c[-1] = -1.0            # maximize s
    A_ub, b_ub = [], []
    for i in range(K):
        row = np.zeros(n + K + 1)
        row[:n] = Z_train[:, i]; row[n + i] = 1.0; row[-1] = 1.0
        A_ub.append(row); b_ub.append(thr)
    A_eq = np.zeros((1, n + K + 1)); A_eq[0, :n] = 1.0
    bounds = [(0, None)] * n + [(-q, q)] * K + [(None, None)]
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=A_eq, b_eq=[1.0], bounds=bounds, method='highs')
    if r.status != 0:
        return -np.inf, None
    return float(-r.fun), r.x[:n]


def pgd_suppress(probe, x0, eps, steps=20, restarts=3, lr=None):
    """Minimize max_i score_i over the ball; success if max < thr."""
    lr = lr or eps / 4
    x0_t = torch.as_tensor(x0, device='cuda')
    best = 1.0
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(_SEED + r)
        delta = (torch.rand(x0_t.shape, generator=g, device='cuda')
                 * 2 - 1) * eps
        delta = delta.detach().requires_grad_(True)
        for _ in range(steps):
            x = (x0_t + delta).clamp(0, 1)
            m = probe(x).max()
            grad = torch.autograd.grad(m, delta)[0]
            with torch.no_grad():
                delta -= lr * grad.sign()
                delta.clamp_(-eps, eps)
        with torch.no_grad():
            mv = float(probe((x0_t + delta).clamp(0, 1)).max())
        best = min(best, mv)
        if best < _S_THR:
            break
    return best < _S_THR, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=20)
    p.add_argument('--eps', type=str, default='1,2,4,8')
    p.add_argument('--n-samples', type=int, default=200)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--candidate-pool', type=int, default=120)
    args = p.parse_args()
    eps_list = [float(t) / 255.0 for t in args.eps.split(',')]

    from transformers import DetrForObjectDetection
    model = DetrForObjectDetection.from_pretrained(
        'facebook/detr-resnet-50').eval().cuda()

    files = sorted(_COCO.glob('*.jpg'))
    rng = np.random.default_rng(_SEED)
    perm = rng.permutation(len(files))

    # --- instance selection: confident clean detection, low margin ---
    cand = []
    with torch.no_grad():
        for i in perm[:args.candidate_pool]:
            x0 = load_image(files[i])
            xt = torch.as_tensor(x0, device='cuda').reshape(1, 3, _IMG, _IMG)
            xt = (xt - torch.tensor(_MEAN, device='cuda').view(1, 3, 1, 1)) \
                / torch.tensor(_STD, device='cuda').view(1, 3, 1, 1)
            probs = model(pixel_values=xt).logits.softmax(-1)[0]  # (100, 92)
            fg = probs[:, :-1]                       # drop no-object class
            top_q = fg.max(dim=1).values             # per-query best score
            if float(top_q.max()) < _CONF_CLEAN:
                continue
            qbest = int(top_q.argmax())
            cls = int(fg[qbest].argmax())
            scores_cls = probs[:, cls]
            kq = torch.topk(scores_cls, args.k).indices.tolist()
            kscores = probs[kq, cls]
            margin = float(kscores.min()) - _S_THR
            if margin <= 0:
                continue
            cand.append(dict(file=files[i].name, cls=cls, kq=kq,
                             margin=margin))
    cand.sort(key=lambda d: d['margin'])
    cand = cand[:args.n_images]
    print(f'[detr] selected {len(cand)} lowest-margin instances '
          f'(pool {args.candidate_pool})', flush=True)

    _OUT.mkdir(parents=True, exist_ok=True)
    (_OUT / 'detr_instances.json').write_text(json.dumps(cand, indent=1))

    out_csv = _OUT / 'detr_suppression_screen.csv'
    n_hold = args.n_samples // 4
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for inst in cand:
            x0 = load_image(_COCO / inst['file'])
            probe = DetrProbe(model, inst['kq'], inst['cls']).cuda().eval()
            for eps in eps_list:
                t0 = time.time()
                row = {k: '' for k in _FIELDS}
                row.update({'image': inst['file'],
                            'eps': f'{eps*255:.3g}_255',
                            'target_class': inst['cls'], 'K': args.k,
                            'clean_margin': f"{inst['margin']:.4f}"})
                try:
                    lb = np.clip(x0 - eps, 0, 1)
                    ub = np.clip(x0 + eps, 0, 1)
                    S = []
                    with torch.no_grad():
                        for s0 in range(0, args.n_samples, 50):
                            b = min(50, args.n_samples - s0)
                            x = rng.uniform(lb, ub, size=(b, lb.size)
                                            ).astype(np.float32)
                            S.append(probe(torch.as_tensor(
                                x, device='cuda')).cpu().numpy())
                    S = np.concatenate(S).astype(np.float64)  # (N, K)
                    Z_tr, Z_ho = S[n_hold:], S[:n_hold]
                    q = float(np.quantile(
                        [hull_linf_distance(Z_tr, z) for z in Z_ho], 0.95))
                    sample_sat = bool((S.max(axis=1) <= _S_THR).any())
                    atk_sat, atk_best = pgd_suppress(probe, x0, eps)
                    s_star, lam = mechanism_lp(Z_tr, q, _S_THR)
                    s_star_q0, _ = mechanism_lp(Z_tr, 0.0, _S_THR)
                    support = int((lam > 1e-6).sum()) if lam is not None else 0
                    spars = ''
                    if lam is not None and support:
                        wpt = Z_tr.T @ lam
                        d_w = np.sort(np.abs(Z_tr - wpt).max(axis=1))[:8].mean()
                        typ = np.median([np.sort(np.abs(Z_tr - z).max(axis=1)
                                                 )[1:9].mean()
                                         for z in Z_tr[::20]])
                        spars = f'{d_w / max(typ, 1e-9):.2f}'
                    # modes: distinct sets of above-threshold probe queries
                    modes = len({tuple(rw > _S_THR) for rw in S})
                    gap = bool((not sample_sat) and (not atk_sat)
                               and s_star >= 0)
                    row.update({'q': f'{q:.5f}',
                                'sample_sat': sample_sat,
                                'attack_sat': atk_sat,
                                's_star': f'{s_star:.4f}',
                                's_star_q0': f'{s_star_q0:.4f}',
                                'witness_support': support,
                                'sparsity_ratio': spars,
                                'n_modes': modes, 'gap': gap})
                except Exception as e:
                    row['error'] = f'{type(e).__name__}: {e}'
                row['wall_s'] = f'{time.time() - t0:.1f}'
                w.writerow(row)
                f.flush()
                print(f"{inst['file']} eps={row['eps']}: q={row['q']} "
                      f"sampleSAT={row['sample_sat']} "
                      f"atkSAT={row['attack_sat']} s*={row['s_star']} "
                      f"gap={row['gap']} {row['error'][:60]}", flush=True)
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
