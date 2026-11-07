"""Missing top-1 attack lane + audit for the compound-nuisance runs.

WHY THIS EXISTS. ``compound_run.py`` called the attack once, against
the TOP-5 margin, and wrote the result only to the top-5 row. The
top-1 rows therefore have an EMPTY ``attack_sat`` column, and the
tally that read it reported "0/50 attack-SAT" for top-1 — an artifact
of an unfilled column, not a measurement. That figure is retracted;
this script measures it properly.

What it does, per instance of a completed compound run:
  * ATTACK: 4k random theta + PGD 6x60 on the TOP-1 margin
    (y_c - max competitor), the same budget the top-5 lane used.
  * AUDIT: for every instance whose top-1 verdict was UNSAT, 50k fresh
    random theta + PGD 10x100 on the top-1 margin, reporting the
    measured violation mass with a binomial lower bound against the
    1.1e-3 certified budget — the same protocol as the top-5 audit.

Sanity invariant checked on every row: a top-5 violation implies a
top-1 violation (if the 5th-largest competitor is above y_c, the
largest is too), so any instance already attack-SAT on top-5 must
come back attack-SAT here. Violations of that invariant are flagged.

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.top1_attack_lane \
      [--source compound_headline_resnet50_FINAL_50.csv] \
      [--variant vanilla] [--out compound_top1_attack_r50.csv]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5.compound_nuisance import (
    CompoundNuisanceNet, param_box,
)
from examples.FlowConformal.experiments.exp9_top5.stageA_run import (
    top1_margin,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_N_AUDIT = 50_000
_MASS_BUDGET = 1.1e-3

_FIELDS = ['image', 'true_class', 'clean_top5_margin', 'ours_top1_verdict',
           'cb_top1_verdict', 'top5_attack_sat',
           'top1_attack_min_margin', 'top1_attack_sat',
           'audit_n_viol', 'audit_frac', 'audit_lo95', 'audit_mass_ok',
           'invariant_ok', 'wall_s']


def _binom_lo95(k, n):
    from scipy.stats import beta as bd
    return 0.0 if k == 0 else float(bd.ppf(0.025, k, n - k + 1))


def _attack_top1(net, lb, ub, c, steps=60, restarts=6, n_rand=4000,
                 seed=_SEED):
    """Same budget/shape as compound_nuisance._attack, top-1 objective."""
    lb_t = torch.as_tensor(lb, dtype=torch.float32, device='cuda')
    ub_t = torch.as_tensor(ub, dtype=torch.float32, device='cuda')
    best = float('inf')
    g0 = torch.Generator(device='cuda').manual_seed(seed)
    with torch.no_grad():
        for s in range(0, n_rand, 256):
            n = min(256, n_rand - s)
            th = lb_t + (ub_t - lb_t) * torch.rand((n, len(lb)),
                                                   generator=g0,
                                                   device='cuda')
            best = min(best, float(top1_margin(net(th), c).min()))
    if best <= 0:
        return best
    lr = (ub_t - lb_t) / 8.0
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(seed + r)
        th = lb_t + (ub_t - lb_t) * torch.rand((8, len(lb)), generator=g,
                                               device='cuda')
        th = th.detach().requires_grad_(True)
        for _ in range(steps):
            m = top1_margin(net(th.clamp(lb_t, ub_t)), c).min()
            grad = torch.autograd.grad(m, th)[0]
            with torch.no_grad():
                th -= lr * grad.sign()
                th.clamp_(lb_t, ub_t)
        with torch.no_grad():
            best = min(best, float(top1_margin(
                net(th.clamp(lb_t, ub_t)), c).min()))
        if best <= 0:
            break
    return best


def _audit_top1(net, lb, ub, c, rng):
    th = rng.uniform(lb, ub, size=(_N_AUDIT, len(lb))).astype(np.float32)
    marg = np.empty(_N_AUDIT)
    with torch.no_grad():
        for s in range(0, _N_AUDIT, 512):
            y = net(torch.as_tensor(th[s:s + 512], device='cuda'))
            marg[s:s + 512] = top1_margin(y, c).cpu().numpy()
    k = int((marg <= 0).sum())
    pgd = _attack_top1(net, lb, ub, c, steps=100, restarts=10, n_rand=1,
                       seed=_SEED + 991)
    return k, k / _N_AUDIT, _binom_lo95(k, _N_AUDIT), float(
        min(marg.min(), pgd))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=str,
                   default='compound_headline_resnet50_FINAL_50.csv')
    p.add_argument('--variant', type=str, default='vanilla')
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--out', type=str,
                   default='compound_top1_attack_r50.csv')
    args = p.parse_args()

    d = pd.read_csv(_OUT / args.source)
    d['error'] = d['error'].fillna('')
    t1 = d[(d.spec == 'top1') & (d.error == '')].set_index('image')
    t5 = d[(d.spec == 'top5') & (d.error == '')].set_index('image')
    lb, ub = param_box(args.scale)
    rng = np.random.default_rng(_SEED + 4242)

    out_csv = _OUT / args.out
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new:
        w.writeheader()
        f.flush()
    done = set()
    if not new:
        done = set(pd.read_csv(out_csv)['image'].astype(str))

    n_sat = n_cert = n_viol = n_bad_inv = 0
    todo = [i for i in t1.index if i not in done]
    print(f'{len(t1)} instances, {len(done)} already done, '
          f'{len(todo)} to run', flush=True)
    for n, image in enumerate(todo):
        r1, r5 = t1.loc[image], t5.loc[image]
        c = int(r1['true_class'])
        t0 = time.time()
        x0 = preprocess_image(SAMPLE_IMAGES_DIR / image)
        net = CompoundNuisanceNet(x0, args.variant).cuda().eval()
        row = {k: '' for k in _FIELDS}
        row.update({'image': image, 'true_class': c,
                    'clean_top5_margin': r5['clean_top5_margin'],
                    'ours_top1_verdict': r1['ours_verdict'],
                    'cb_top1_verdict': r1['cb_verdict'],
                    'top5_attack_sat': str(r5['attack_sat'])})
        atk = _attack_top1(net, lb, ub, c)
        sat = atk <= 0
        n_sat += sat
        row['top1_attack_min_margin'] = f'{atk:.4f}'
        row['top1_attack_sat'] = str(sat)
        # top-5 violation must imply top-1 violation
        inv_ok = (str(r5['attack_sat']) != 'True') or sat
        row['invariant_ok'] = str(inv_ok)
        n_bad_inv += (not inv_ok)
        if r1['ours_verdict'] == 'UNSAT':
            n_cert += 1
            k, frac, lo95, worst = _audit_top1(net, lb, ub, c, rng)
            ok = lo95 <= _MASS_BUDGET
            n_viol += (not ok)
            row.update({'audit_n_viol': k, 'audit_frac': f'{frac:.2e}',
                        'audit_lo95': f'{lo95:.2e}',
                        'audit_mass_ok': str(ok)})
            if worst < atk:
                row['top1_attack_min_margin'] = f'{worst:.4f}'
                row['top1_attack_sat'] = str(worst <= 0)
        row['wall_s'] = f'{time.time() - t0:.1f}'
        w.writerow(row)
        f.flush()
        print(f"[{n + 1}/{len(todo)}] {image[:30]:30s} "
              f"top1_atk={row['top1_attack_min_margin']:>9s} "
              f"SAT={row['top1_attack_sat']:5s} "
              f"ours={r1['ours_verdict']:11s} cb={r1['cb_verdict']:8s} "
              f"audit={row['audit_frac'] or '-':>8s}"
              f"/{row['audit_mass_ok'] or '-'}"
              f"{'' if inv_ok else '  !!! INVARIANT VIOLATION'}",
              flush=True)
        del net
        torch.cuda.empty_cache()
    f.close()
    print(f'\nDONE: top-1 attack-SAT {n_sat}/{len(todo)} | '
          f'audited {n_cert} top-1 certificates, {n_viol} mass violations | '
          f'invariant violations {n_bad_inv}')
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
