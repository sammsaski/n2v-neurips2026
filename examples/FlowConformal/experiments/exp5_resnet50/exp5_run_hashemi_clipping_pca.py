"""Exp 5 — Hashemi Clipping-Block (+PCA) baseline on ResNet-50 / ImageNet.

Identical instances to ``exp5_run_ours`` (same manifest, same eps grid,
same falsifier settings), verified with the fixed-shape clipping-block
conformal reach set at the same (epsilon, m, ell) conformal operating
point. PCA-deflation config matches the paper's exp2 protocol for
high-output-dim classifiers (raw clipping solves m LPs with
2*output_dim constraints each — intractable at 1000-D).

Usage::

    cd <repo root>
    python -m \
      examples.FlowConformal.experiments.exp5_resnet50.exp5_run_hashemi_clipping_pca \
      --smoke
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import sys
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.baselines._common import (
    halfspace_disjoint_from_box,
    torch_callable,
)
from examples.FlowConformal.experiments.exp5_resnet50.exp5_run_ours import (
    _save_cex,
    _true_class_of,
)
from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    DEFAULT_N_IMAGES,
    DEFAULT_TIMEOUT_S,
    list_instances,
)
from n2v.probabilistic import verify
from n2v.sets import Box
from n2v.utils.falsify import falsify

_SEED = 47
_BENCHMARK = 'resnet50_imagenet'
_EPSILON = 0.001
_DEFAULT_M = 8000
_DEFAULT_PCA_COMPONENTS = 32
_OUT_DIR = Path(__file__).resolve().parent / 'outputs'

# Falsifier settings mirror exp5_run_ours (parity: both lanes get the
# same APGD SAT detector).
_FALSIFIER = dict(method='apgd', n_restarts=3, n_steps=25)

_FIELDS = [
    'benchmark', 'instance', 'eps', 'true_class', 'verdict',
    'wall_s', 'timeout_s',
    'm', 'ell', 'epsilon', 'pca_components', 'training_samples',
    'coverage', 'confidence', 'cert_margin',
    'cex_path', 'cex_pred_class', 'error', 'timestamp',
]


def _cert_margin(spec, lb: np.ndarray, ub: np.ndarray) -> float:
    """Closed-form certified spec margin of a box reach set.

    For each disjunct halfspace (unsafe iff G y <= g), the box's margin
    is min_{y in box} (G y) - g = (G+ . lb + G- . ub) - g; the box is
    disjoint from the shifted unsafe set {G y <= g + gamma} iff
    margin > gamma. The certified margin is the min over disjuncts
    (and over AND-groups' rows). Positive iff verdict UNSAT.
    """
    lb = np.asarray(lb).flatten()
    ub = np.asarray(ub).flatten()
    margins = []
    groups = spec if isinstance(spec, list) else [spec]
    for grp in groups:
        Hg = grp['Hg'] if isinstance(grp, dict) else [grp]
        for hs in Hg:
            G = np.asarray(hs.G, dtype=np.float64)
            g = np.asarray(hs.g, dtype=np.float64).flatten()
            row_min = (G.clip(min=0) @ lb + G.clip(max=0) @ ub) - g
            # A conjunction (multi-row) disjunct is escaped when ANY
            # row is violated -> its margin is the max over rows.
            margins.append(float(row_min.max()))
    return float(min(margins))


def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


def _run_one_instance(loader, *, seed: int, pca_components: int,
                      m: int, use_falsifier: bool = True,
                      n_workers: 'int | None' = None) -> dict:
    try:
        network, boxes, spec, name = loader()
    except Exception as e:
        return {'verdict': 'ERROR', 'error': f'load {type(e).__name__}: {e}'}

    if torch.cuda.is_available():
        try:
            network = network.cuda()
        except Exception as e:
            return {'verdict': 'ERROR',
                    'error': f'gpu_move {type(e).__name__}: {e}'}

    assert len(boxes) == 1, 'exp5 instances are single-box'
    lb, ub = boxes[0]
    cex_path, cex_pred = '', ''

    if use_falsifier:
        try:
            fals_result, fals_cex = falsify(
                model=network,
                lb=np.asarray(lb), ub=np.asarray(ub),
                property=spec,
                method=_FALSIFIER['method'],
                seed=seed,
                n_restarts=_FALSIFIER['n_restarts'],
                n_steps=_FALSIFIER['n_steps'],
            )
            if fals_result == 0 and fals_cex is not None:
                cex_x_arr, cex_y_arr = fals_cex
                cex_path, cex_pred = _save_cex(
                    f'cb__{name}',
                    {'x': cex_x_arr, 'y': cex_y_arr})
                return {
                    'verdict': 'SAT',
                    'm': m, 'ell': m - 1, 'epsilon': _EPSILON,
                    'pca_components': pca_components,
                    'training_samples': m // 2,
                    'cex_path': cex_path,
                    'cex_pred_class': str(cex_pred),
                    'error': '',
                }
        except Exception:
            pass

    # torch_callable already chunks forwards (batch_size param) — the
    # baseline-side equivalent of the pipeline's forward_batch_size.
    model_fn = torch_callable(network, batch_size=256)
    input_set = Box(np.asarray(lb).flatten(), np.asarray(ub).flatten())
    try:
        pbox = verify(
            model=model_fn,
            input_set=input_set,
            m=m, ell=m - 1,
            epsilon=_EPSILON,
            surrogate='clipping_block',
            pca_components=pca_components,
            seed=seed,
            verbose=False,
            surrogate_n_workers=n_workers,
        )
    except Exception as e:
        return {'verdict': 'ERROR',
                'error': f'verify {type(e).__name__}: {e}'}

    disjoint = halfspace_disjoint_from_box(spec, pbox.lb, pbox.ub)
    verdict = 'UNSAT' if disjoint is True else 'UNKNOWN'
    try:
        margin = f'{_cert_margin(spec, pbox.lb, pbox.ub):.6f}'
    except Exception:
        margin = ''
    return {
        'verdict': verdict,
        'm': m, 'ell': m - 1, 'epsilon': _EPSILON,
        'pca_components': pca_components,
        'training_samples': m // 2,
        'coverage': f'{pbox.coverage:.4f}',
        'confidence': f'{pbox.confidence:.4f}',
        'cert_margin': margin,
        'cex_path': cex_path, 'cex_pred_class': str(cex_pred),
        'error': '',
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=DEFAULT_N_IMAGES)
    p.add_argument('--eps', type=str, default='0.5,1,2,4')
    p.add_argument('--pca-components', type=int,
                   default=_DEFAULT_PCA_COMPONENTS)
    p.add_argument('--m', type=int, default=_DEFAULT_M)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--instance-idx', type=int, default=None)
    p.add_argument('--list-instances', action='store_true')
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--no-falsifier', action='store_true')
    p.add_argument('--n-workers', type=int, default=None,
                   help='LP-stage parallelism (default: library default '
                        'of 4; pass ~cpu_count for full-machine timing)')
    p.add_argument('--model-variant', choices=('vanilla', 'robust_linf4'),
                   default='vanilla')
    p.add_argument('--spec-mode',
                   choices=('argmax', 'superclass_logit', 'superclass_prob'),
                   default='argmax')
    p.add_argument('--tau', type=float, default=None)
    p.add_argument('--output-csv', type=Path, default=None)
    args = p.parse_args()

    eps_list = tuple(float(t) / 255.0 for t in args.eps.split(','))
    variant = args.model_variant
    benchmark = (_BENCHMARK if variant == 'vanilla'
                 else 'resnet50robust_imagenet')
    if args.spec_mode != 'argmax':
        from examples.FlowConformal.experiments.exp5_resnet50.superclass import (
            list_superclass_instances,
        )
        assert variant == 'vanilla', 'superclass specs are vanilla-only'
        benchmark = f'resnet50_{args.spec_mode}'
        instances = list_superclass_instances(
            n_images=args.n_images, eps_list=eps_list,
            mode=args.spec_mode, tau=args.tau)
    else:
        instances = list_instances(
            n_images=args.n_images, eps_list=eps_list,
            timeout_s=DEFAULT_TIMEOUT_S, variant=variant)

    if args.list_instances:
        for idx, (name, _loader, t) in enumerate(instances):
            print(f'{idx} {t} {name}')
        return

    out_csv = (args.output_csv if args.output_csv is not None
               else _OUT_DIR / f'exp5_{benchmark}_hashemi_clipping_pca.csv')
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    append_mode = False
    if args.instance_idx is not None:
        if not (0 <= args.instance_idx < len(instances)):
            print(f'--instance-idx out of range [0, {len(instances)})',
                  file=sys.stderr)
            sys.exit(2)
        instances = [instances[args.instance_idx]]
        append_mode = True
    elif args.start_idx > 0:
        instances = instances[args.start_idx:]
        append_mode = True
    if args.smoke:
        instances = instances[:1]
        print('[smoke] running only the first instance', flush=True)

    print(f'[{_BENCHMARK} CB+PCA] {len(instances)} instances -> {out_csv}',
          flush=True)
    print(f'[{_BENCHMARK} CB+PCA] m={args.m} pca_K={args.pca_components} '
          f'SEED={_SEED}', flush=True)

    counts: dict = {}
    t_start = time.time()
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    csv_mode = 'a' if (append_mode and file_exists) else 'w'
    with open(out_csv, csv_mode, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        if csv_mode == 'w':
            writer.writeheader()
            f.flush()

        for k, (name, loader, timeout_s) in enumerate(instances, start=1):
            elapsed = time.time() - t_start
            print(f'[{k}/{len(instances)} t={elapsed:.0f}s] {name}',
                  flush=True)
            t0 = time.time()
            torch.manual_seed(_SEED)
            np.random.seed(_SEED)
            try:
                row = _run_one_instance(
                    loader, seed=_SEED,
                    pca_components=args.pca_components, m=args.m,
                    use_falsifier=not args.no_falsifier,
                    n_workers=args.n_workers)
            except Exception as e:
                row = {'verdict': 'ERROR',
                       'error': f'{type(e).__name__}: {e}'}
            wall_s = time.time() - t0

            img_file, tag = name.split('+eps')
            out_row = {_f: '' for _f in _FIELDS}
            out_row.update({
                'benchmark': benchmark,
                'instance': name,
                'eps': tag,
                'true_class': _true_class_of(img_file, variant),
                'timeout_s': timeout_s,
                'timestamp': _now_iso(),
            })
            out_row.update(row)
            if not out_row.get('wall_s'):
                out_row['wall_s'] = f'{wall_s:.1f}'
            writer.writerow(out_row)
            f.flush()
            counts[row['verdict']] = counts.get(row['verdict'], 0) + 1
            print(f'    verdict={row["verdict"]}  wall={wall_s:.1f}s',
                  flush=True)

    print('\n=== Sweep complete ===')
    print(f'Wrote {out_csv}')
    print(f'Counts: {counts}')

    if args.smoke:
        bad = {'ERROR', 'TIMEOUT', 'SKIPPED'}
        if any(counts.get(v, 0) > 0 for v in bad):
            print(f'[smoke] FAIL: counts={counts}', file=sys.stderr)
            sys.exit(1)
        print(f'[smoke] PASS (counts={counts}).')


if __name__ == '__main__':
    main()
