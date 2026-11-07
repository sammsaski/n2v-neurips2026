"""Rebuttal sweep — per-benchmark hyperparameter probes on the paper's
UNKNOWN instances (Exp 1 benchmarks).

Motivation (discussion-phase): the paper's config used only 5-35% of
the per-instance VNN-COMP budget on Exp 1 while leaving UNKNOWNs on
the table (acasxu 41, linearizenn 5, dist_shift 2, tllverify 1).
This driver re-runs ONLY those UNKNOWN instances under escalated
configs that still fit the per-row budget, and scores each config by:

  * unknown -> UNSAT conversions on ground-truth-UNSAT instances
  * unknown -> SAT conversions on ground-truth-SAT instances
  * NEW FALSE UNSATs (ground-truth SAT but certified) — must stay 0
  * wall vs the VNN-COMP per-row budget (honesty: over-budget rows
    are flagged and don't count as wins)

The per-benchmark winner then justifies a full re-run of that
benchmark (separate invocation of exp1_run_ours with the winning
config, Phase-2 deliverable).

Usage::

    python -m examples.FlowConformal.experiments.exp_sweep.sweep_unknowns \
        --benchmark acasxu_2023 --configs control,e4k,e4k_nt20k,e4k_fals
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments._ground_truth_lookup import (
    lookup_ground_truth,
)
from examples.FlowConformal.experiments.exp1_vnncomp_subset._benchmarks import (
    EXP1_BENCHMARKS,
    PER_BENCHMARK_CONFIG,
    list_instances,
    load_one_instance,
)
from n2v.probabilistic.verify_flow import run_verification_pipeline

_SEED = 47
_OUT_DIR = Path(__file__).resolve().parent / 'outputs'
_EXP1_OUT = (Path(__file__).resolve().parent.parent
             / 'exp1_vnncomp_subset' / 'outputs')

# Config presets: overrides on top of the benchmark's paper config.
# All chosen to remain within the smallest per-row budgets observed
# (acasxu ~116 s median); larger-budget benchmarks have more headroom.
CONFIG_PRESETS = {
    'control': {},
    'e4k': {'flow_epochs': 4000},
    'e4k_nt20k': {'flow_epochs': 4000, 'n_train': 20_000},
    'e4k_fals': {'flow_epochs': 4000,
                 'falsifier_method': 'random+pgd+apgd',
                 'falsifier_n_restarts': 10,
                 'falsifier_n_steps': 100},
    'm32k': {'m': 32_000, 'ell': 31_999},
    'e8k': {'flow_epochs': 8000},
}

_FIELDS = [
    'benchmark', 'config', 'instance', 'verdict', 'ground_truth',
    'outcome', 'wall_s', 'budget_s', 'over_budget',
    'coverage', 'q', 'error', 'timestamp',
]


def _unknown_instances(benchmark: str):
    """(name, loader, budget) for instances the committed run left
    UNKNOWN.

    Matching is by ROW INDEX: the committed exp1 CSVs were written by
    iterating ``list_instances`` in order, and instance-name formats
    vary per benchmark (ACAS Xu names carry only the onnx path), so
    positional matching is the reliable join. Sanity-checked by
    asserting equal lengths.
    """
    committed = _EXP1_OUT / f'exp1_{benchmark}_ours.csv'
    with open(committed) as f:
        rows = list(csv.DictReader(f))
    instances = list_instances(benchmark)  # (onnx_rel, vnn_rel, timeout)
    if len(rows) != len(instances):
        raise RuntimeError(
            f'{benchmark}: committed CSV has {len(rows)} rows but '
            f'list_instances gives {len(instances)} — cannot match '
            f'positionally')
    return [instances[i] for i, row in enumerate(rows)
            if row['verdict'] == 'UNKNOWN']


def _instance_name(onnx_rel: str, vnn_rel: str) -> str:
    """Ground-truth CSV key format: '<onnx name>+<vnnlib name>'."""
    return f'{Path(onnx_rel).name}+{Path(vnn_rel).name}'


def _run_one(benchmark: str, onnx_rel: str, vnn_rel: str,
             cfg: dict, preset: dict) -> dict:
    network, boxes, spec = load_one_instance(benchmark, onnx_rel, vnn_rel)
    if torch.cuda.is_available():
        network = network.cuda()

    merged = dict(cfg)
    merged.update({k: v for k, v in preset.items()
                   if not k.startswith('falsifier')})
    fals_method = preset.get(
        'falsifier_method', cfg.get('falsifier_method', 'apgd'))
    fals_kwargs = {
        'n_restarts': preset.get('falsifier_n_restarts',
                                 cfg.get('falsifier_n_restarts', 3)),
        'n_steps': preset.get('falsifier_n_steps',
                              cfg.get('falsifier_n_steps', 25)),
    }

    box_results = []
    for lb, ub in boxes:
        r = run_verification_pipeline(
            network=network,
            input_lb=np.asarray(lb).flatten(),
            input_ub=np.asarray(ub).flatten(),
            spec=spec,
            alpha=merged['alpha'],
            m=merged.get('m', 8000),
            ell=merged.get('ell', 7999),
            seed=_SEED,
            flow_config=merged['flow_config'],
            n_train=merged['n_train'],
            flow_epochs=merged['flow_epochs'],
            scenario_n_samples=merged['scenario_n_samples'],
            scenario_beta=0.001,
            verification_method=merged['verification_method'],
            amls_max_levels=merged['amls_max_levels'],
            use_falsifier=True,
            sat_backend=fals_method,
            sat_backend_kwargs=fals_kwargs,
        )
        box_results.append(r)
        if r['verdict'] == 'SAT':
            break
    verdicts = [r['verdict'] for r in box_results]
    if 'SAT' in verdicts:
        result = next(r for r in box_results if r['verdict'] == 'SAT')
    elif all(v == 'UNSAT' for v in verdicts):
        result = box_results[0]
    else:
        result = next(r for r in box_results if r['verdict'] == 'UNKNOWN')
    return result


def main():
    global _SEED
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True, choices=EXP1_BENCHMARKS)
    p.add_argument('--configs', type=str,
                   default='control,e4k,e4k_nt20k,e4k_fals')
    p.add_argument('--all-instances', action='store_true',
                   help='run ALL benchmark instances (full re-run with a '
                        'chosen winning config), not just the committed '
                        'UNKNOWNs')
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--max-instances', type=int, default=None)
    p.add_argument('--seed', type=int, default=_SEED,
                   help='pipeline seed (multi-seed stability runs)')
    p.add_argument('--output-csv', type=Path, default=None)
    args = p.parse_args()
    _SEED = args.seed

    benchmark = args.benchmark
    cfg = PER_BENCHMARK_CONFIG[benchmark]
    presets = [c.strip() for c in args.configs.split(',')]
    for c in presets:
        if c not in CONFIG_PRESETS:
            raise SystemExit(f'unknown config preset {c!r}')

    if args.all_instances:
        instances = list_instances(benchmark)
        default_name = (f'rerun_full_{benchmark}_'
                        f'{"_".join(presets)}.csv')
    else:
        instances = _unknown_instances(benchmark)
        default_name = f'sweep_unknowns_{benchmark}.csv'
    if args.start_idx:
        instances = instances[args.start_idx:]
    if args.max_instances:
        instances = instances[:args.max_instances]
    out_csv = (args.output_csv if args.output_csv is not None
               else _OUT_DIR / default_name)
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'[sweep {benchmark}] {len(instances)} instances x '
          f'{len(presets)} configs -> {out_csv}', flush=True)

    tally: dict = {}
    append = args.start_idx > 0 and out_csv.exists()
    with open(out_csv, 'a' if append else 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        if not append:
            writer.writeheader()
        for onnx_rel, vnn_rel, budget in instances:
            name = _instance_name(onnx_rel, vnn_rel)
            gt = lookup_ground_truth('exp1', benchmark, name)
            for preset_name in presets:
                t0 = time.time()
                torch.manual_seed(_SEED)
                np.random.seed(_SEED)
                row = {_f: '' for _f in _FIELDS}
                row.update({'benchmark': benchmark, 'config': preset_name,
                            'instance': name, 'ground_truth': gt or '',
                            'budget_s': budget,
                            'timestamp': _dt.datetime.now(
                                tz=_dt.timezone.utc).isoformat()})
                try:
                    r = _run_one(benchmark, onnx_rel, vnn_rel, cfg,
                                 CONFIG_PRESETS[preset_name])
                    wall = time.time() - t0
                    v = r['verdict']
                    over = bool(budget and wall > budget)
                    if v == 'UNKNOWN':
                        outcome = 'still_unknown'
                    elif over:
                        outcome = 'over_budget'
                    elif gt and v == gt:
                        outcome = 'converted_correct'
                    elif gt and v != gt:
                        outcome = ('FALSE_UNSAT' if v == 'UNSAT'
                                   else 'MISMATCH')
                    else:
                        outcome = 'converted_no_gt'
                    row.update({
                        'verdict': v, 'outcome': outcome,
                        'wall_s': f'{wall:.1f}',
                        'over_budget': str(over),
                        'coverage': (f"{r.get('coverage_empirical'):.4f}"
                                     if r.get('coverage_empirical')
                                     is not None else ''),
                        'q': (f"{r.get('q'):.4f}"
                              if r.get('q') is not None else ''),
                    })
                except Exception as e:
                    row.update({'verdict': 'ERROR', 'outcome': 'error',
                                'wall_s': f'{time.time() - t0:.1f}',
                                'error': f'{type(e).__name__}: {e}'})
                writer.writerow(row)
                f.flush()
                key = (preset_name, row['outcome'])
                tally[key] = tally.get(key, 0) + 1
                print(f"  [{preset_name}] {name}: {row['verdict']} "
                      f"({row['outcome']}, {row['wall_s']}s"
                      f"/{budget}s)", flush=True)

    print('\n=== tally (config, outcome): count ===')
    for k in sorted(tally):
        print(f'  {k}: {tally[k]}')
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
