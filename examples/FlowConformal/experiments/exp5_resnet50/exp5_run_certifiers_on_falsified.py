"""Certifier-only verdicts on the FALSIFIED instances of an exp5 campaign.

The exp5 pipeline is sequential (falsifier first), so the raw
certifier never ran on falsified instances and the deterministic-
grading false-UNSAT rate is unmeasurable from the campaign CSVs: a
screen-then-certify tool could claim a perfect record by construction
(Sam's point, 2026-08-01). This runner re-runs a certifier with the
falsifier DISABLED on exactly the instances the campaign recorded as
SAT. Combined with the high-budget APGD audit of the certified set,
this completes the ledger: false-UNSAT = (raw certified) AND
(counterexample exists), measured on every instance.

Lanes:
  ours  flow + conformal + bounded-AMLS union (EXP5_CONFIG, falsifier
        off; the AMLS witness path can still detect -> SAT_WITNESS-
        equivalent 'SAT' verdicts with counterexamples)
  cb    PCA-32 hull + conformal inflation, m=8000 (the campaign's CB
        convention), falsifier off

Usage:
  python -m examples.FlowConformal.experiments.exp5_resnet50.\
exp5_run_certifiers_on_falsified --lane ours [--model-variant robust_linf4]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

_OUT_DIR = Path(__file__).resolve().parent / 'outputs'
_SEED = 47


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lane', choices=('ours', 'cb'), required=True)
    p.add_argument('--model-variant', default='robust_linf4',
                   choices=('vanilla', 'robust_linf4'))
    p.add_argument('--eps', type=str, default='1,2,4,8')
    p.add_argument('--n-images', type=int, default=50)
    args = p.parse_args()

    from examples.FlowConformal.experiments.exp5_resnet50.\
        instance_generator import list_instances

    bench = ('resnet50_imagenet' if args.model_variant == 'vanilla'
             else 'resnet50robust_imagenet')
    ours_csv = _OUT_DIR / f'exp5_{bench}_ours.csv'
    with open(ours_csv) as f:
        sat_names = {row['instance'] for row in csv.DictReader(f)
                     if row['verdict'] == 'SAT'}
    print(f'[{args.lane}] {len(sat_names)} falsified instances in '
          f'{ours_csv.name}', flush=True)

    eps_list = tuple(float(t) / 255.0 for t in args.eps.split(','))
    instances = [(n, ld, t) for (n, ld, t) in
                 list_instances(n_images=args.n_images,
                                eps_list=eps_list,
                                variant=args.model_variant)
                 if n in sat_names]
    print(f'[{args.lane}] matched {len(instances)} loaders', flush=True)

    out_csv = (_OUT_DIR
               / f'exp5_{bench}_{args.lane}_on_falsified.csv')
    fields = ['instance', 'eps', 'lane', 'verdict', 'wall_s', 'error']
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
        f.flush()
    done = set()
    if not new:
        import pandas as pd
        done = set(pd.read_csv(out_csv)['instance'].astype(str))

    if args.lane == 'ours':
        from examples.FlowConformal.experiments.exp5_resnet50.\
            exp5_run_ours import EXP5_CONFIG, _run_one_instance
        cfg = dict(EXP5_CONFIG) | {'use_falsifier': False}
        run = lambda ld: _run_one_instance(ld, cfg, seed=_SEED)
    else:
        from examples.FlowConformal.experiments.exp5_resnet50.\
            exp5_run_hashemi_clipping_pca import _run_one_instance
        run = lambda ld: _run_one_instance(
            ld, seed=_SEED, pca_components=32, m=8000,
            use_falsifier=False)

    for k, (name, loader, _t) in enumerate(instances, start=1):
        if name in done:
            continue
        t0 = time.time()
        r = run(loader)
        img, tag = name.split('+eps')
        w.writerow({'instance': name, 'eps': tag, 'lane': args.lane,
                    'verdict': r.get('verdict', 'ERROR'),
                    'wall_s': f'{time.time() - t0:.1f}',
                    'error': r.get('error', '')})
        f.flush()
        print(f'[{k}/{len(instances)}] {name[:44]:44s} '
              f'{args.lane}={r.get("verdict")} '
              f'({time.time() - t0:.0f}s)', flush=True)
    f.close()
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
