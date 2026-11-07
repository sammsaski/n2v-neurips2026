"""Exp 5 — high-budget APGD audit of UNSAT decisions.

Reads the ours CSV, re-attacks every UNSAT-decided instance with an
escalated APGD budget (default 10 restarts x 100 steps vs the
pipeline's 3 x 25), and writes an audit CSV. A flip (attack succeeds
on a certified-UNSAT instance) is reported, not suppressed: it is
compatible with the probabilistic certificate whenever the violating
region's W-mass is below the certified bound (icicle geometry, paper
§4.2) — but it is exactly the number a skeptical reviewer wants to see
measured.

Usage::

    cd <repo root>
    python -m \
      examples.FlowConformal.experiments.exp5_resnet50.exp5_run_apgd_audit \
      [--ours-csv PATH] [--n-restarts 10] [--n-steps 100]
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp5_resnet50.exp5_run_ours import (
    _save_cex,
)
from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    list_instances,
)
from n2v.utils.falsify import falsify

_SEED = 1047  # deliberately different from the pipeline's seed 47
_OUT_DIR = Path(__file__).resolve().parent / 'outputs'

_FIELDS = [
    'instance', 'eps', 'audit_verdict', 'flipped', 'wall_s',
    'method', 'seed', 'n_restarts', 'n_steps',
    'cex_path', 'cex_pred_class', 'error', 'timestamp',
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-variant', choices=('vanilla', 'robust_linf4'),
                   default='vanilla')
    p.add_argument('--ours-csv', type=Path, default=None)
    p.add_argument('--output-csv', type=Path,
                   default=None)
    p.add_argument('--n-images', type=int, default=50)
    p.add_argument('--eps', type=str, default='0.5,1,2,4')
    p.add_argument('--n-restarts', type=int, default=10)
    p.add_argument('--n-steps', type=int, default=100)
    p.add_argument('--method', type=str, default='apgd',
                   help="falsifier method, e.g. 'apgd' or the full "
                        "'random+pgd+apgd' ensemble (battery mode)")
    p.add_argument('--seed', type=int, default=_SEED)
    p.add_argument('--only-instances-csv', type=Path, default=None,
                   help='optional CSV with an "instance" column; audit '
                        'only those (e.g. survivors of a prior pass)')
    args = p.parse_args()

    bench = ('resnet50_imagenet' if args.model_variant == 'vanilla'
             else 'resnet50robust_imagenet')
    if args.ours_csv is None:
        args.ours_csv = _OUT_DIR / f'exp5_{bench}_ours.csv'
    out_csv = (args.output_csv if args.output_csv is not None
               else _OUT_DIR / f'exp5_{bench}_apgd_audit.csv')

    with open(args.ours_csv) as f:
        unsat_names = {row['instance'] for row in csv.DictReader(f)
                       if row['verdict'] == 'UNSAT'}
    print(f'[audit] {len(unsat_names)} UNSAT instances in {args.ours_csv}')
    if args.only_instances_csv is not None:
        with open(args.only_instances_csv) as f:
            keep = {row['instance'] for row in csv.DictReader(f)}
        unsat_names &= keep
        print(f'[audit] restricted to {len(unsat_names)} instances from '
              f'{args.only_instances_csv}')

    eps_list = tuple(float(t) / 255.0 for t in args.eps.split(','))
    instances = [(n, ld, t) for (n, ld, t) in
                 list_instances(n_images=args.n_images, eps_list=eps_list,
                                variant=args.model_variant)
                 if n in unsat_names]
    print(f'[audit] matched {len(instances)} instance loaders')

    n_flip = 0
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        for k, (name, loader, _t) in enumerate(instances, start=1):
            t0 = time.time()
            row = {_f: '' for _f in _FIELDS}
            img_file, tag = name.split('+eps')
            row.update({
                'instance': name, 'eps': tag,
                'method': args.method, 'seed': args.seed,
                'n_restarts': args.n_restarts, 'n_steps': args.n_steps,
                'timestamp': _dt.datetime.now(
                    tz=_dt.timezone.utc).isoformat(),
            })
            try:
                network, boxes, spec, _ = loader()
                if torch.cuda.is_available():
                    network = network.cuda()
                lb, ub = boxes[0]
                res, cex = falsify(
                    model=network, lb=np.asarray(lb), ub=np.asarray(ub),
                    property=spec, method=args.method, seed=args.seed,
                    n_restarts=args.n_restarts, n_steps=args.n_steps)
                if res == 0 and cex is not None:
                    n_flip += 1
                    cex_path, cex_pred = _save_cex(
                        f'audit_s{args.seed}__{name}',
                        {'x': cex[0], 'y': cex[1]})
                    row.update({'audit_verdict': 'CEX_FOUND',
                                'flipped': 'True',
                                'cex_path': cex_path,
                                'cex_pred_class': str(cex_pred)})
                else:
                    row.update({'audit_verdict': 'NO_CEX',
                                'flipped': 'False'})
            except Exception as e:
                row.update({'audit_verdict': 'ERROR',
                            'error': f'{type(e).__name__}: {e}'})
            row['wall_s'] = f'{time.time() - t0:.1f}'
            writer.writerow(row)
            f.flush()
            print(f'[audit {k}/{len(instances)}] {name}: '
                  f'{row["audit_verdict"]}', flush=True)

    print(f'\n[audit] done: {n_flip}/{len(instances)} UNSAT decisions '
          f'flipped by escalated APGD ({args.n_restarts}x{args.n_steps}). '
          f'Wrote {out_csv}')


if __name__ == '__main__':
    main()
