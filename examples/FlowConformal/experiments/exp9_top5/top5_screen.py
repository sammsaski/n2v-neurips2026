"""Independent verification screen for the top-5/affine Tier-1 candidate.

Re-derives the writing session's gap-rate claim (62% at R20/S10/T10)
with this session's hardened instrument: a REAL attack lane (dense
4-dim theta-grid + PGD refinement — near-exhaustive in parameter
space) plus the hull(+)ball subset-LP mechanism test with q printed on
every row. Gap rate counts only attack-surviving cells.

Per (image, box): unsafe iff at least 5 competitors reach y_c.
CB fails iff ANY 5-subset of the top-M confusables admits a point of
conv(S) (+) B_inf(q) with y_j >= y_c for the whole subset (M
pre-registered generous at 12 -> C(12,5) = 792 subset LPs,
early-exited).

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.top5_screen \
      [--n-images 12] [--boxes R10S5T5,R20S10T10,R5S2T2] [--n-samples 200]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, load_manifest, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    AffineParamResNet50, param_box, top5_margin,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_M = 12          # confusable pool for CB's subset enumeration (generous)
_Q_PCT = 95

_FIELDS = ['image', 'true_class', 'box', 'clean_top5_margin', 'q',
           'sample_sat', 'attack_sat', 'attack_min_margin',
           'ours_q001_margin', 'ours_ok', 'cb_fail', 'first_bad_subset',
           'n_subsets_checked', 'wall_s', 'error']


def parse_box(tag):
    r, s, t = re.match(r'R([\d.]+)S([\d.]+)T([\d.]+)', tag).groups()
    return param_box(float(r), float(s), float(t))


def hull_linf_distance(Z, p):
    n, K = Z.shape
    c = np.zeros(n + 1); c[-1] = 1.0
    A_ub, b_ub = [], []
    for i in range(K):
        row = np.zeros(n + 1); row[:n] = Z[:, i]; row[-1] = -1.0
        A_ub.append(row); b_ub.append(p[i])
        row2 = np.zeros(n + 1); row2[:n] = -Z[:, i]; row2[-1] = -1.0
        A_ub.append(row2); b_ub.append(-p[i])
    A_eq = np.zeros((1, n + 1)); A_eq[0, :n] = 1.0
    r = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq,
                b_eq=[1.0], bounds=[(0, None)] * n + [(0, None)],
                method='highs')
    return float(r.x[-1]) if r.status == 0 else np.inf


def subset_feasible(Z, q, c_col, subset_cols):
    """Feasibility: exists hull(+)ball point with z_j >= z_c for all j
    in the subset. Vars [lam (n), e (K)]."""
    n, K = Z.shape
    A_ub, b_ub = [], []
    for j in subset_cols:
        row = np.zeros(n + K)
        row[:n] = Z[:, c_col] - Z[:, j]
        row[n + c_col] = 1.0
        row[n + j] = -1.0
        A_ub.append(row); b_ub.append(0.0)   # (z_c - z_j) <= 0
    A_eq = np.zeros((1, n + K)); A_eq[0, :n] = 1.0
    bounds = [(0, None)] * n + [(-q, q)] * K
    r = linprog(np.zeros(n + K), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=A_eq, b_eq=[1.0], bounds=bounds, method='highs')
    return r.status == 0


def pgd_attack(net, lb, ub, true_class, steps=25, restarts=3):
    lb_t = torch.as_tensor(lb, dtype=torch.float32, device='cuda')
    ub_t = torch.as_tensor(ub, dtype=torch.float32, device='cuda')
    best = float('inf')
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(_SEED + r)
        th = lb_t + (ub_t - lb_t) * torch.rand(
            (8, 4), generator=g, device='cuda')
        th = th.detach().requires_grad_(True)
        lr = float((ub_t - lb_t).max()) / 8
        for _ in range(steps):
            m = top5_margin(net(th.clamp(lb_t, ub_t)), true_class).min()
            grad = torch.autograd.grad(m, th)[0]
            with torch.no_grad():
                th -= lr * grad.sign()
                th.clamp_(lb_t, ub_t)
        with torch.no_grad():
            best = min(best, float(top5_margin(
                net(th.clamp(lb_t, ub_t)), true_class).min()))
        if best <= 0:
            break
    return best


def grid_attack(net, lb, ub, true_class):
    axes = [np.linspace(lb[i], ub[i], n)
            for i, n in enumerate((9, 5, 5, 5))]
    G = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 4)
    worst = float('inf')
    with torch.no_grad():
        for s in range(0, len(G), 256):
            th = torch.as_tensor(G[s:s + 256], dtype=torch.float32,
                                 device='cuda')
            worst = min(worst, float(top5_margin(net(th),
                                                 true_class).min()))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=12)
    p.add_argument('--boxes', type=str, default='R10S5T5,R20S10T10,R5S2T2')
    p.add_argument('--n-samples', type=int, default=200)
    args = p.parse_args()
    boxes = args.boxes.split(',')

    man = load_manifest('vanilla')
    recs = [man['images'][i] for i in man['permutation']
            if man['images'][i]['correct']]

    # rank correct images by clean top-5 margin (needs clean logits)
    from examples.FlowConformal.experiments.exp5_resnet50._assets import (
        load_network,
    )
    net0 = load_network('vanilla').cuda()
    scored = []
    with torch.no_grad():
        for rec in recs[:80]:
            x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
            y = net0(torch.as_tensor(x0, device='cuda').unsqueeze(0))
            m5 = float(top5_margin(y, rec['class_idx'])[0])
            comp = y[0].clone(); comp[rec['class_idx']] = -1e9
            topM = torch.topk(comp, _M).indices.tolist()
            scored.append((m5, rec, topM))
    scored.sort(key=lambda t: t[0])
    chosen = scored[:args.n_images]
    del net0
    torch.cuda.empty_cache()

    _OUT.mkdir(parents=True, exist_ok=True)
    (_OUT / 'top5_instances.json').write_text(json.dumps(
        [{'file': r['file'], 'class': r['class_idx'],
          'clean_top5_margin': m, 'topM': tm} for m, r, tm in chosen],
        indent=1))

    rng = np.random.default_rng(_SEED)
    out_csv = _OUT / 'top5_screen.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for m5, rec, topM in chosen:
            x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
            net = AffineParamResNet50(x0).cuda().eval()
            c = rec['class_idx']
            probe_cols = [c] + topM          # 13 probe classes
            for tag in boxes:
                t0 = time.time()
                row = {k: '' for k in _FIELDS}
                row.update({'image': rec['file'], 'true_class': c,
                            'box': tag,
                            'clean_top5_margin': f'{m5:.3f}'})
                try:
                    lb, ub = parse_box(tag)
                    th = rng.uniform(lb, ub,
                                     size=(args.n_samples, 4)
                                     ).astype(np.float32)
                    Y = []
                    with torch.no_grad():
                        for s in range(0, len(th), 128):
                            Y.append(net(torch.as_tensor(
                                th[s:s + 128], device='cuda')).cpu())
                    Y = torch.cat(Y)
                    marg = top5_margin(Y, c).numpy()
                    S = Y[:, probe_cols].numpy().astype(np.float64)
                    n_hold = args.n_samples // 4
                    Z_tr, Z_ho = S[n_hold:], S[:n_hold]
                    q = float(np.quantile(
                        [hull_linf_distance(Z_tr, z) for z in Z_ho],
                        _Q_PCT / 100))
                    grid_min = grid_attack(net, lb, ub, c)
                    pgd_min = pgd_attack(net, lb, ub, c)
                    atk_min = min(grid_min, pgd_min)
                    cb_fail, first_bad, checked = False, '', 0
                    order = sorted(range(1, _M + 1),
                                   key=lambda j: -Z_tr[:, j].mean())
                    for sub in itertools.combinations(order, 5):
                        checked += 1
                        if subset_feasible(Z_tr, q, 0, list(sub)):
                            cb_fail, first_bad = True, str(sub)
                            break
                    q001 = float(np.quantile(marg, 0.001))
                    row.update({
                        'q': f'{q:.5f}',
                        'sample_sat': bool((marg <= 0).any()),
                        'attack_sat': bool(atk_min <= 0),
                        'attack_min_margin': f'{atk_min:.3f}',
                        'ours_q001_margin': f'{q001:.3f}',
                        'ours_ok': bool(q001 > 0),
                        'cb_fail': cb_fail,
                        'first_bad_subset': first_bad,
                        'n_subsets_checked': checked,
                    })
                except Exception as e:
                    row['error'] = f'{type(e).__name__}: {e}'
                row['wall_s'] = f'{time.time() - t0:.1f}'
                w.writerow(row)
                f.flush()
                print(f"{rec['file']} {tag}: q={row['q']} "
                      f"atkSAT={row['attack_sat']}({row['attack_min_margin']}) "
                      f"oursOK={row['ours_ok']} cbFail={row['cb_fail']} "
                      f"{row['error'][:60]}", flush=True)
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
