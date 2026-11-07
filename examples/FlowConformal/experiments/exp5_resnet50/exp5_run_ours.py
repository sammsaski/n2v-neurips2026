"""Exp 5 — bounded-AMLS (ours) runner on ResNet-50 / ImageNet.

Rebuttal experiment: local robustness of torchvision ResNet-50
(25M params, 150,528-dim input, 1,000-dim output) at genuine
full-dimensional l-inf balls, eps in {0.5, 1, 2, 4}/255 around
correctly-classified public sample images. Spec = argmax preservation
(999-disjunct OR), verified with the single-chain union variant of
bounded AMLS. Falsifier ON (APGD) so large-eps SAT instances are
caught and reported.

No sound verifier can decide these instances (no VNN-COMP edition has
fielded ResNet-50; see exp5_run_abcrown_probe.py for the documented
attempt). There is deliberately NO ground-truth column here — trust is
established by certificate parameters, falsification-resistance
(exp5_run_apgd_audit.py), and cross-method agreement. See README.md.

Usage::

    cd <repo root>

    # Smoke (1 instance):
    python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_ours \
        --smoke

    # G1 pilot cell (2 images x 1 eps, tight config):
    python -m ... --n-images 2 --eps 2 --flow-config tight \
        --output-csv .../pilot_tight.csv

    # Full grid (50 images x 4 eps):
    nohup python -u -m \
        examples.FlowConformal.experiments.exp5_resnet50.exp5_run_ours \
        > .../exp5_resnet50_ours.log 2>&1 &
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

from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    DEFAULT_EPS_LIST,
    DEFAULT_N_IMAGES,
    DEFAULT_TIMEOUT_S,
    eps_tag,
    list_instances,
)
from n2v.probabilistic.verify_flow import run_verification_pipeline

_SEED = 47
_BENCHMARK = 'resnet50_imagenet'
_OUT_DIR = Path(__file__).resolve().parent / 'outputs'

# Defaults mirror the exp2 high-output-dim benchmarks (tinyimagenet /
# cifar100): base flow, n_train=10k, 2k epochs, amls_bounded_union.
# forward_batch_size=256 bounds GPU memory for the 150,528-dim inputs
# (the whole reason for the chunked-_forward patch).
EXP5_CONFIG = dict(
    flow_config='base',
    n_train=10_000,
    flow_epochs=2_000,
    scenario_n_samples=2_000,
    alpha=0.001,
    verification_method='amls_bounded_union',
    amls_max_levels=30,
    use_falsifier=True,
    falsifier_method='apgd',
    falsifier_n_restarts=3,
    falsifier_n_steps=25,
    forward_batch_size=256,
)

_FIELDS = [
    'benchmark', 'instance', 'eps', 'true_class', 'verdict',
    'wall_s', 'train_s', 'verify_s',
    'timeout_s', 'coverage', 'q', 'epsilon_total', 'delta_total',
    'amls_bounded_eps_2_upper', 'amls_bounded_detected_unsafe',
    'amls_levels_used', 'flow_config', 'n_train', 'flow_epochs',
    'cex_path', 'cex_pred_class', 'error', 'timestamp',
]


def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


def _fmt(v, spec):
    return f'{v:{spec}}' if v is not None else ''


def _save_cex(name: str, ce: dict) -> tuple:
    """Counterexamples are 150k-dim — store as .npz, path in the CSV."""
    cex_dir = _OUT_DIR / 'cex'
    cex_dir.mkdir(parents=True, exist_ok=True)
    safe = name.replace('/', '_').replace('+', '__')
    path = cex_dir / f'{safe}.npz'
    x = np.asarray(ce['x']).flatten()
    y = np.asarray(ce['y']).flatten()
    np.savez_compressed(path, x=x, y=y)
    return str(path.relative_to(_OUT_DIR)), int(np.argmax(y))


def _run_one_instance(loader, cfg: dict, *, seed: int) -> dict:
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
    try:
        r = run_verification_pipeline(
            network=network,
            input_lb=np.asarray(lb).flatten(),
            input_ub=np.asarray(ub).flatten(),
            spec=spec,
            alpha=cfg['alpha'],
            seed=seed,
            flow_config=cfg['flow_config'],
            n_train=cfg['n_train'],
            flow_epochs=cfg['flow_epochs'],
            scenario_n_samples=cfg['scenario_n_samples'],
            scenario_beta=0.001,
            verification_method=cfg['verification_method'],
            amls_max_levels=cfg['amls_max_levels'],
            use_falsifier=cfg['use_falsifier'],
            sat_backend=cfg['falsifier_method'],
            sat_backend_kwargs={
                'n_restarts': cfg['falsifier_n_restarts'],
                'n_steps': cfg['falsifier_n_steps'],
            },
            forward_batch_size=cfg['forward_batch_size'],
        )
    except NotImplementedError as e:
        return {'verdict': 'SKIPPED',
                'error': f'unsupported_spec {type(e).__name__}: {e}'}
    except Exception as e:
        return {'verdict': 'ERROR',
                'error': f'runfailed {type(e).__name__}: {e}'}

    cex_path, cex_pred = '', ''
    if r.get('counterexample') is not None:
        cex_path, cex_pred = _save_cex(name, r['counterexample'])
    amls_lvls = r.get('amls_levels_used')
    return {
        'verdict': r['verdict'],
        'wall_s': _fmt(r.get('total_time_s'), '.1f'),
        'train_s': _fmt(r.get('flow_train_time_s'), '.1f'),
        'verify_s': _fmt(r.get('verification_time_s'), '.1f'),
        'coverage': _fmt(r.get('coverage_empirical'), '.4f'),
        'q': _fmt(r.get('q'), '.4f'),
        'epsilon_total': _fmt(r.get('epsilon_total'), '.4f'),
        'delta_total': _fmt(r.get('delta_total'), '.4f'),
        'amls_bounded_eps_2_upper': _fmt(
            r.get('amls_bounded_eps_2_upper'), '.4e'),
        'amls_bounded_detected_unsafe': str(
            r.get('amls_bounded_detected_unsafe', '')),
        'amls_levels_used': str(amls_lvls) if amls_lvls is not None else '',
        'cex_path': cex_path, 'cex_pred_class': str(cex_pred),
        'error': '',
    }


def _parse_eps_arg(s: str) -> tuple:
    """'0.5,1,2,4' (numerators over 255) -> eps tuple."""
    return tuple(float(tok) / 255.0 for tok in s.split(','))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=DEFAULT_N_IMAGES)
    p.add_argument('--eps', type=str, default='0.5,1,2,4',
                   help='comma list of l-inf radii as numerators over '
                        '255 (default "0.5,1,2,4")')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--instance-idx', type=int, default=None,
                   help='Run only the instance at this 0-based index '
                        'and APPEND to CSV.')
    p.add_argument('--list-instances', action='store_true',
                   help='Print "<idx> <timeout_s> <name>" per instance, '
                        'exit.')
    p.add_argument('--start-idx', type=int, default=0,
                   help='Skip instances before this index (resume).')
    p.add_argument('--output-csv', type=Path, default=None)
    # Pilot knobs (G1): override flow config without editing code.
    p.add_argument('--flow-config', choices=('base', 'tight'), default=None)
    p.add_argument('--flow-epochs', type=int, default=None)
    p.add_argument('--n-train', type=int, default=None)
    p.add_argument('--forward-batch-size', type=int, default=None)
    p.add_argument('--no-falsifier', action='store_true')
    p.add_argument('--model-variant', choices=('vanilla', 'robust_linf4'),
                   default='vanilla')
    p.add_argument('--spec-mode',
                   choices=('argmax', 'superclass_logit', 'superclass_prob'),
                   default='argmax',
                   help='argmax = 999-disjunct union (exp5 default); '
                        'superclass_* = single dense halfspace over the '
                        'dog synsets (Plan-v2 Tier 1)')
    p.add_argument('--tau', type=float, default=None,
                   help='superclass threshold (default 0.5 prob / 0 logit)')
    args = p.parse_args()

    cfg = dict(EXP5_CONFIG)
    if args.flow_config is not None:
        cfg['flow_config'] = args.flow_config
    if args.flow_epochs is not None:
        cfg['flow_epochs'] = args.flow_epochs
    if args.n_train is not None:
        cfg['n_train'] = args.n_train
    if args.forward_batch_size is not None:
        cfg['forward_batch_size'] = args.forward_batch_size
    if args.no_falsifier:
        cfg['use_falsifier'] = False

    eps_list = _parse_eps_arg(args.eps)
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
        # single dense halfspace -> plain bounded AMLS, not the union chain
        cfg['verification_method'] = 'amls_bounded'
    else:
        instances = list_instances(
            n_images=args.n_images, eps_list=eps_list,
            timeout_s=DEFAULT_TIMEOUT_S, variant=variant)

    if args.list_instances:
        for idx, (name, _loader, t) in enumerate(instances):
            print(f'{idx} {t} {name}')
        return

    out_csv = (args.output_csv if args.output_csv is not None
               else _OUT_DIR / f'exp5_{benchmark}_ours.csv')
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    append_mode = False
    if args.instance_idx is not None:
        if not (0 <= args.instance_idx < len(instances)):
            print(f'--instance-idx {args.instance_idx} out of range '
                  f'[0, {len(instances)})', file=sys.stderr)
            sys.exit(2)
        instances = [instances[args.instance_idx]]
        append_mode = True
    elif args.start_idx > 0:
        instances = instances[args.start_idx:]
        append_mode = True
    if args.smoke:
        instances = instances[:1]
        print('[smoke] running only the first instance', flush=True)

    print(f'[{benchmark}] {len(instances)} instances -> {out_csv}',
          flush=True)
    print(f'[{benchmark}] Config: {cfg} variant={variant} SEED={_SEED}',
          flush=True)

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
                row = _run_one_instance(loader, cfg, seed=_SEED)
            except Exception as e:
                row = {'verdict': 'ERROR',
                       'error': f'{type(e).__name__}: {e}'}
            wall_s = time.time() - t0

            # eps / class metadata straight from the instance name and
            # loader-independent manifest (name = '<file>+eps<tag>').
            img_file, tag = name.split('+eps')
            out_row = {_f: '' for _f in _FIELDS}
            out_row.update({
                'benchmark': benchmark,
                'instance': name,
                'eps': tag,
                'true_class': _true_class_of(img_file, variant),
                'timeout_s': timeout_s,
                'flow_config': cfg['flow_config'],
                'n_train': cfg['n_train'],
                'flow_epochs': cfg['flow_epochs'],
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
    print(f'Total wall-clock: {(time.time() - t_start) / 60:.1f} min')
    print(f'Counts: {counts}')

    if args.smoke:
        bad = {'ERROR', 'TIMEOUT', 'SKIPPED'}
        if any(counts.get(v, 0) > 0 for v in bad):
            print(f'[smoke] FAIL: counts={counts}', file=sys.stderr)
            sys.exit(1)
        print(f'[smoke] PASS: pipeline ran end-to-end (counts={counts}).')


_CLASS_CACHE: dict = {}


def _true_class_of(img_file: str, variant: str = 'vanilla') -> str:
    if variant not in _CLASS_CACHE:
        from examples.FlowConformal.experiments.exp5_resnet50._assets import (
            load_manifest,
        )
        _CLASS_CACHE[variant] = {
            rec['file']: rec['class_idx']
            for rec in load_manifest(variant)['images']
        }
    return str(_CLASS_CACHE[variant].get(img_file, ''))


if __name__ == '__main__':
    main()
