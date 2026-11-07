"""tau-hat estimation (Appendix E KS diagnostic, made concrete).

Per instance: calibrate the flow once, then compare the spec-margin
distribution of (a) TRUE network outputs under W restricted to the
conformal region {s(y) <= q} against (b) the flow's pushforward of the
truncated latent ball pi_q. The two-sample KS statistic on the margin
functional phi is the spec-relevant instantiation of Definition 3's
conditional TV budget: the unsafe events of every spec are sublevel
sets {phi <= t}, and KS on phi is the sup-discrepancy over exactly
that event class.

Reported per benchmark: median/max tau-hat and the DKW finite-sample
band. Honesty note carried into the rebuttal: projection-KS
LOWER-bounds TV; tau-hat is a diagnostic consistent with small tau to
pair with Theorem 4, not a certified upper bound.

Usage:
  python -m examples.FlowConformal.experiments.exp_sweep.tau_hat_probe \
      --benchmark acasxu_2023|metaroom_2023|cifar100_2024 [--n-instances 10]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from n2v.probabilistic.verify_flow import (
    _calibrate_flow_for_spec, _forward,
)
from n2v.probabilistic.flow.scenario_verify import (
    sample_truncated_gaussian_ball,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_N = 4000

_FIELDS = ['benchmark', 'instance', 'tau_hat_ks', 'dkw_band',
           'tail_mass_true', 'tail_mass_flow',
           'n_true_incov', 'n_flow', 'q', 'coverage', 'wall_s', 'error']


def _phi(Y_w, groups):
    """min over disjuncts of (max over rows of G.y - g), whitened."""
    phis = []
    for grp in groups:
        for hs in (grp if isinstance(grp, list) else [grp]):
            G = np.asarray(hs.G); g = np.asarray(hs.g).flatten()
            phis.append((Y_w @ G.T - g[None, :]).max(axis=1))
    return np.min(np.stack(phis, axis=1), axis=1)


def _ks(a, b):
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side='right') / len(a)
    cb = np.searchsorted(b, allv, side='right') / len(b)
    return float(np.abs(ca - cb).max())


def probe(benchmark, onnx_rel, vnn_rel, cfg, loader_fn):
    net, boxes, spec = loader_fn(benchmark, onnx_rel, vnn_rel)
    if torch.cuda.is_available():
        net = net.cuda()
    lb, ub = (np.asarray(v).flatten() for v in boxes[0])
    calib = _calibrate_flow_for_spec(
        net, lb, ub, spec,
        alpha=0.001, m=8000, ell=7999,
        n_train=cfg.get('n_train', 5000),
        flow_epochs=cfg.get('flow_epochs', 2000),
        flow_config=cfg.get('flow_config', 'base'), seed=_SEED,
        forward_batch_size=256)
    flow, q = calib['flow'], calib['q']
    ym, ys = calib['y_mean'].cpu(), calib['y_std'].cpu()
    groups = calib['whitened_groups']

    # (a) true outputs under W, restricted to the conformal region
    rng = np.random.default_rng(_SEED + 999)
    x = rng.uniform(lb, ub, size=(_N, lb.size)).astype(np.float32)
    Yw = ((_forward(net, x, batch_size=256).cpu() - ym) / ys).numpy()
    s = calib['base_score_fn'](torch.as_tensor(Yw, dtype=torch.float32))
    mask = (s.detach().cpu().numpy() <= q)
    phi_true = _phi(Yw[mask].astype(np.float64), groups)

    # (b) flow pushforward of the truncated latent ball
    d = calib['output_dim']
    Z = sample_truncated_gaussian_ball(q, d, _N)
    with torch.no_grad():
        # match the pipeline's discretization (score + AMLS use rk4/30);
        # dopri5 defaults would compare against a different object than
        # the one the certificate is computed on.
        Yf = flow.inverse(torch.as_tensor(Z, dtype=torch.float32),
                          method='rk4', n_steps=30,
                          ).detach().cpu().numpy().astype(np.float64)
    phi_flow = _phi(Yf, groups)

    tau = _ks(phi_true, phi_flow)
    dkw = float(np.sqrt(np.log(2 / 0.05) / (2 * min(len(phi_true),
                                                    len(phi_flow)))))
    tail_true = float((phi_true <= 0).mean())
    tail_flow = float((phi_flow <= 0).mean())
    return {'tau_hat_ks': f'{tau:.4f}', 'dkw_band': f'{dkw:.4f}',
            'tail_mass_true': f'{tail_true:.5f}',
            'tail_mass_flow': f'{tail_flow:.5f}',
            'n_true_incov': int(mask.sum()), 'n_flow': _N,
            'q': f'{q:.4f}',
            'coverage': f"{calib['coverage_empirical']:.4f}", 'error': ''}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True)
    p.add_argument('--n-instances', type=int, default=10)
    args = p.parse_args()

    if args.benchmark == 'cifar100_2024':
        from examples.FlowConformal.experiments.exp2_prob_scale._benchmarks import (
            PER_BENCHMARK_CONFIG, list_instances, load_one_instance,
        )
        cfg = PER_BENCHMARK_CONFIG[args.benchmark]
        rows = list_instances(args.benchmark, n=args.n_instances)
        cells = [(nm, (lambda ld=ld: load_one_instance(args.benchmark, ld)[:3]))
                 for nm, ld, _t in rows]
        loader = lambda b, fn, _unused=None: fn()
        items = [(nm, fn) for nm, fn in cells]
    else:
        from examples.FlowConformal.experiments.exp1_vnncomp_subset._benchmarks import (
            PER_BENCHMARK_CONFIG, list_instances, load_one_instance,
        )
        cfg = PER_BENCHMARK_CONFIG[args.benchmark]
        rows = list_instances(args.benchmark)[:args.n_instances]
        items = [(f'{Path(o).name}+{Path(v).name}',
                  (lambda o=o, v=v: load_one_instance(args.benchmark, o, v)))
                 for o, v, _t in rows]

    out_csv = _OUT / f'tau_hat_{args.benchmark}.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for name, fn in items:
            t0 = time.time()
            row = {k: '' for k in _FIELDS}
            row.update({'benchmark': args.benchmark, 'instance': name})
            try:
                net, boxes, spec = fn()
                row.update(probe(args.benchmark, None, None, cfg,
                                 lambda *_a, n=net, b=boxes, s=spec: (n, b, s)))
            except Exception as e:
                row['error'] = f'{type(e).__name__}: {e}'
            row['wall_s'] = f'{time.time() - t0:.1f}'
            w.writerow(row)
            f.flush()
            print(f"{name}: tau={row.get('tau_hat_ks','')} "
                  f"dkw={row.get('dkw_band','')} {row['error'][:90]}",
                  flush=True)
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
