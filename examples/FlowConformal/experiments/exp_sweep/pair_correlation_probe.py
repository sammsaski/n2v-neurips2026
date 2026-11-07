"""Mechanism probe: binding-pair score correlation vs box overpay.

The rebuttal's mechanism claim: an argmax/difference-spec verdict binds
on one (c, j) score pair; a per-coordinate calibrated box overpays on
that pair exactly when the two scores' perturbation-induced
fluctuations are strongly positively correlated (the box prices
independent extremes; the true difference barely moves). This probe
measures, per instance:

  * the binding disjunct (lowest empirical margin quantile),
  * rho  = Pearson correlation of the binding pair's scores over the
    input ball,
  * overpay = s_box / s_true, where s_true is the empirical downside
    spread of the DIFFERENCE score and s_box the sum of the two
    coordinates' individual downside spreads (what a per-coordinate
    box must pay). Gaussian benchmarks: rho=0 -> ~1.41 max; rho->1 ->
    unbounded; rho->-1 -> ~1.

Predictions to validate (before pre-registering anything):
  dist_shift, metaroom (paper wins on argmax-shaped specs) -> high rho
  robust-R50 frontier (measured verdict/margin parity)      -> low rho
  FARE-CLIP zero-shot (proposed headline)                   -> very high rho

Usage:
  python -m examples.FlowConformal.experiments.exp_sweep.pair_correlation_probe \
      --benchmark dist_shift_2023 --n-instances 6 [--n-samples 4000]
  python -m ... --benchmark resnet50robust --n-instances 6
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from n2v.probabilistic.verify_flow import _forward
from n2v.sets.halfspace import HalfSpace

_OUT_DIR = Path(__file__).resolve().parent / 'outputs'
_SEED = 47

_FIELDS = ['benchmark', 'instance', 'binding_pair', 'rho_binding',
           'overpay_ratio', 'margin_emp_q', 'margin_boxstyle_q',
           'mean_top5_rho', 'n_samples', 'error']


def _disjunct_rows(spec):
    """Yield (G_row, g_scalar) per disjunct (1-row disjuncts only)."""
    groups = spec if isinstance(spec, list) else [spec]
    for grp in groups:
        if isinstance(grp, HalfSpace):
            hs_list = [grp]
        elif isinstance(grp, dict):
            hg = grp['Hg']
            hs_list = hg if isinstance(hg, list) else [hg]
        else:
            hs_list = [grp]
        for hs in hs_list:
            G = np.asarray(hs.G, dtype=np.float64)
            g = np.asarray(hs.g, dtype=np.float64).flatten()
            if G.shape[0] == 1:
                yield G[0], float(g[0])


def probe_instance(network, lb, ub, spec, n_samples: int,
                   rng: np.random.Generator) -> dict:
    lb = np.asarray(lb).flatten()
    ub = np.asarray(ub).flatten()
    x = rng.uniform(lb, ub, size=(n_samples, lb.size)).astype(np.float32)
    Y = _forward(network, x, batch_size=256).cpu().numpy().astype(np.float64)

    q = 0.001  # probe at the pipeline's miscoverage level

    best = None
    margins_per_disjunct = []
    for G_row, g_val in _disjunct_rows(spec):
        # unsafe iff G.y <= g  -> safety margin per sample = G.y - g
        marg = Y @ G_row - g_val
        mq = np.quantile(marg, q)
        margins_per_disjunct.append((mq, G_row, g_val, marg))
    if not margins_per_disjunct:
        return {'error': 'no single-row disjuncts'}
    margins_per_disjunct.sort(key=lambda t: t[0])
    mq, G_row, g_val, marg = margins_per_disjunct[0]

    nz = np.nonzero(G_row)[0]
    if len(nz) == 2 and np.isclose(G_row[nz].sum(), 0.0):
        # difference direction  +1/-1: identify (c, j)
        c = int(nz[np.argmax(G_row[nz])])
        j = int(nz[np.argmin(G_row[nz])])
        yc, yj = Y[:, c], Y[:, j]
        rho = float(np.corrcoef(yc, yj)[0, 1])
        pair = f'{c}-{j}'
        # downside spreads at level q
        s_c = float(np.median(yc) - np.quantile(yc, q))
        s_j = float(np.quantile(yj, 1 - q) - np.median(yj))
        diff = yc - yj
        s_true = float(np.median(diff) - np.quantile(diff, q))
        overpay = (s_c + s_j) / max(s_true, 1e-12)
        margin_emp = float(np.quantile(diff, q) - g_val * 0)
        margin_box = float((np.median(diff)) - (s_c + s_j))
        # correlations among top-5 nearest competitor margins
        comp = [t for t in margins_per_disjunct[:5]]
        rhos = []
        for _, Gr, _, _ in comp:
            nz2 = np.nonzero(Gr)[0]
            if len(nz2) == 2:
                a = int(nz2[np.argmax(Gr[nz2])]); b = int(nz2[np.argmin(Gr[nz2])])
                rhos.append(float(np.corrcoef(Y[:, a], Y[:, b])[0, 1]))
        mean5 = float(np.mean(rhos)) if rhos else float('nan')
    else:
        # single-coordinate or dense direction: box is per-direction
        # exact (dim-1 effective) — record and move on
        rho, overpay, pair, mean5 = float('nan'), 1.0, f'dense{len(nz)}', float('nan')
        margin_emp, margin_box = mq, mq

    return {'binding_pair': pair, 'rho_binding': f'{rho:.3f}',
            'overpay_ratio': f'{overpay:.2f}',
            'margin_emp_q': f'{margin_emp:.4f}',
            'margin_boxstyle_q': f'{margin_box:.4f}',
            'mean_top5_rho': f'{mean5:.3f}', 'n_samples': n_samples,
            'error': ''}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True,
                   help="exp1 name, or 'resnet50robust' / 'resnet50'")
    p.add_argument('--n-instances', type=int, default=6)
    p.add_argument('--n-samples', type=int, default=4000)
    p.add_argument('--eps', type=str, default='2',
                   help='(resnet50 variants only) eps numerator/255')
    args = p.parse_args()

    rng = np.random.default_rng(_SEED)
    rows = []
    if args.benchmark.startswith('resnet50'):
        from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
            list_instances,
        )
        variant = ('robust_linf4' if args.benchmark == 'resnet50robust'
                   else 'vanilla')
        eps = (float(args.eps) / 255.0,)
        inst = list_instances(n_images=args.n_instances, eps_list=eps,
                              variant=variant)
        loaders = [(n, (lambda ld=ld: ld())) for n, ld, _t in inst]
    else:
        from examples.FlowConformal.experiments.exp1_vnncomp_subset._benchmarks import (
            list_instances, load_one_instance,
        )
        tri = list_instances(args.benchmark)[:args.n_instances]
        loaders = []
        for onnx_rel, vnn_rel, _t in tri:
            def _mk(o=onnx_rel, v=vnn_rel):
                net, boxes, spec = load_one_instance(args.benchmark, o, v)
                return net, boxes, spec, f'{Path(o).name}+{Path(v).name}'
            loaders.append((f'{Path(onnx_rel).name}+{Path(vnn_rel).name}', _mk))

    out_csv = _OUT_DIR / f'pair_corr_{args.benchmark}.csv'
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for name, mk in loaders:
            row = {k: '' for k in _FIELDS}
            row.update({'benchmark': args.benchmark, 'instance': name})
            try:
                network, boxes, spec, *_ = mk()
                if torch.cuda.is_available():
                    network = network.cuda()
                lb, ub = boxes[0]
                row.update(probe_instance(network, lb, ub, spec,
                                          args.n_samples, rng))
            except Exception as e:
                row['error'] = f'{type(e).__name__}: {e}'
            w.writerow(row)
            f.flush()
            print(f"{name}: pair={row.get('binding_pair','')} "
                  f"rho={row.get('rho_binding','')} "
                  f"overpay={row.get('overpay_ratio','')} "
                  f"{row['error'][:80]}", flush=True)
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
