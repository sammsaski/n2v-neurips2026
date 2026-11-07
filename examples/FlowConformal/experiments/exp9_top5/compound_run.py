"""HEADLINE RUN — top-5 robustness of ResNet-50 under compound
11-parameter nuisance, at one nuisance scale.

Protocol, fixed BEFORE the run (pre-registration):
  * Instances: 20 correctly-classified images taken as an EVEN SPREAD
    across the clean-top-5-margin range of the first 200 manifest
    images (NOT frontier-selected — the screen showed CB fails at
    comfortable margins too, so no thin-margin bias is needed).
  * Input model: theta in R^11 (rot, scale, tx, ty, brightness,
    contrast, gamma, saturation, R/G/B gains), uniform over the
    scale-factor-1.0 box; see compound_nuisance.py for half-widths.
  * Spec: top-5 preservation. Stage D also runs top-1 on the same
    calibration.
  * OURS: paper pipeline (alpha=1e-3, m=8000, base flow, bounded AMLS
    beta=1e-3), joint confidence 0.996.
    ABSTENTION RULE (pre-registered): a chain certification with
    in-ball margin final_phi < 0.15 is reported ABSTAIN, not UNSAT.
    Justification measured beforehand on the affine run: every
    multi-seed-unstable certificate had phi < 0.1, every stable one
    phi > 0.2 (full50_multiseed_boundary.csv).
  * CB: as proposed (arXiv:2509.11838) through n2v objects, m=8000,
    PCA-32, hull + per-dim conformal inflation, confidence 0.997.
  * ATTACK: 4k random theta + PGD 6x60 (main lane). Every certified
    cell then gets a HIGH-BUDGET audit: 50k random theta + PGD 10x100
    with per-coordinate steps, reporting the measured violation mass
    with a binomial lower bound against the 1.1e-3 certified budget.

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.compound_run \
      [--n-images 20] [--scale 1.0]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, load_manifest, load_network, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    top5_margin,
)
from examples.FlowConformal.experiments.exp9_top5.cb_paper_lane import (
    cb_paper_verdict,
)
from examples.FlowConformal.experiments.exp9_top5.compound_nuisance import (
    CompoundNuisanceNet, _attack, param_box,
)
from examples.FlowConformal.experiments.exp9_top5.stageA_run import (
    _ours_lanes, top1_margin,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_M_CONF = 12
_PHI_ABSTAIN = 0.15
_MASS_BUDGET = 1.1e-3
_N_AUDIT = 50_000

_FIELDS = [
    'image', 'true_class', 'clean_top5_margin', 'scale_factor', 'spec',
    'attack_min_margin', 'attack_sat',
    'ours_chain_verdict', 'ours_verdict', 'q', 'coverage', 'delta_total',
    'eps_2_upper', 'final_phi', 'witness_score',
    'cb_verdict', 'cb_confidence', 'cb_sigma_med', 'cb_n_bad_box',
    'audit_n_viol', 'audit_frac', 'audit_lo95', 'audit_mass_ok',
    'ours_calib_s', 'ours_amls_s', 'cb_fit_s', 'cb_calib_s', 'attack_s',
    'error',
]


def _binom_lo95(k, n):
    from scipy.stats import beta as bd
    return 0.0 if k == 0 else float(bd.ppf(0.025, k, n - k + 1))


def cb_job(x0, c, topM, lb, ub, m, lp_workers, variant='vanilla'):
    """CB lane in a separate process, so its ~250 s of CPU-bound hull
    projections overlap the main process's GPU work on the NEXT
    instance. Rebuilds the net locally (CUDA handles are not
    picklable). cb_paper_verdict itself is untouched, so verdicts stay
    bit-identical to the serial path — verified before launch."""
    import torch as _t
    net = CompoundNuisanceNet(x0, variant).cuda().eval()
    try:
        return cb_paper_verdict(net, lb, ub, c, topM, m=m,
                                n_workers=lp_workers)
    finally:
        del net
        _t.cuda.empty_cache()


def _audit(net, lb, ub, c, rng):
    """High-budget falsification + measured violation mass."""
    th = rng.uniform(lb, ub, size=(_N_AUDIT, len(lb))).astype(np.float32)
    marg = np.empty(_N_AUDIT)
    with torch.no_grad():
        for s in range(0, _N_AUDIT, 512):
            y = net(torch.as_tensor(th[s:s + 512], device='cuda'))
            marg[s:s + 512] = top5_margin(y, c).cpu().numpy()
    k = int((marg <= 0).sum())
    pgd = _attack(net, lb, ub, c, steps=100, restarts=10, n_rand=1)
    return k, k / _N_AUDIT, _binom_lo95(k, _N_AUDIT), float(
        min(marg.min(), pgd))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=20)
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--out', type=str, default='compound_headline.csv')
    p.add_argument('--model-variant', type=str, default='vanilla',
                   help="'vanilla' (ResNet-50)")
    p.add_argument('--cb-lp-workers', type=int, default=32,
                   help='LP workers inside the CB process (peak ~32)')
    p.add_argument('--additional', type=int, default=0,
                   help='select this many MORE images by the same '
                        'even-spread rule applied to the pool minus '
                        'whatever is already in --out, and append')
    args = p.parse_args()

    man = load_manifest(args.model_variant)
    recs = [man['images'][i] for i in man['permutation']
            if man['images'][i]['correct']]
    net0 = load_network(args.model_variant).cuda().eval()
    scored = []
    with torch.no_grad():
        for rec in recs[:200]:
            x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
            y = net0(torch.as_tensor(x0, device='cuda').unsqueeze(0))
            m5 = float(top5_margin(y, rec['class_idx'])[0])
            if m5 > 0:
                comp = y[0].clone()
                comp[rec['class_idx']] = -1e9
                topM = torch.topk(comp, _M_CONF).indices.tolist()
                scored.append({'file': rec['file'],
                               'class': rec['class_idx'],
                               'clean_top5_margin': m5, 'topM': topM})
    scored.sort(key=lambda r: r['clean_top5_margin'])
    del net0
    torch.cuda.empty_cache()

    out_path = _OUT / args.out
    if args.additional:
        import pandas as pd
        done = set()
        if out_path.exists():
            done = set(pd.read_csv(out_path)['image'].astype(str))
        pool = [r for r in scored if r['file'] not in done]
        if len(pool) < args.additional:
            raise SystemExit(f'pool exhausted: {len(pool)} left, '
                             f'{args.additional} requested')
        idxs = np.linspace(0, len(pool) - 1, args.additional).astype(int)
        chosen = [pool[i] for i in idxs]
        tag = f'_add{args.additional}'
        print(f'{len(scored)} eligible; {len(done)} already run; '
              f'selecting {len(chosen)} MORE from the remaining '
              f'{len(pool)} by the same even-spread rule', flush=True)
    else:
        idxs = np.linspace(0, len(scored) - 1, args.n_images).astype(int)
        chosen = [scored[i] for i in idxs]
        tag = ''
        print(f'{len(scored)} eligible; selected {len(chosen)}', flush=True)
    (_OUT / f'compound_instances{tag}.json').write_text(
        json.dumps(chosen, indent=1))
    print(f'  margin span {chosen[0]["clean_top5_margin"]:.2f} .. '
          f'{chosen[-1]["clean_top5_margin"]:.2f}', flush=True)

    lb, ub = param_box(args.scale)
    rng = np.random.default_rng(_SEED + 555)
    out_csv = _OUT / args.out
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new:
        w.writeheader()
        f.flush()

    # ---- CB runs in a background process, one instance ahead ----
    import multiprocessing as _mp
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(max_workers=1,
                               mp_context=_mp.get_context('spawn'))
    pending = {}          # idx -> (future, rows, rec)

    def _flush(idx):
        fut, rows, rec = pending.pop(idx)
        try:
            cb = fut.result()
            for s, key in (('top5', 'cb_top5_verdict'),
                           ('top1', 'cb_top1_verdict')):
                rows[s].update({
                    'cb_verdict': cb[key],
                    'cb_confidence': cb['confidence'],
                    'cb_sigma_med': cb['sigma_med_probe'],
                    'cb_n_bad_box': cb['n_bad_box'],
                    'cb_fit_s': cb['fit_s'], 'cb_calib_s': cb['calib_s'],
                })
        except Exception as e:
            for s in rows:
                rows[s]['error'] = (rows[s]['error'] or '') + \
                    f' CB:{type(e).__name__}: {e}'
        for s in ('top5', 'top1'):
            w.writerow(rows[s])
        f.flush()
        r5 = rows['top5']
        print(f"[{idx + 1}/{len(chosen)}] {rec['file'][:26]:26s} "
              f"m5={rec['clean_top5_margin']:5.2f} "
              f"ours={r5['ours_verdict']:11s} cb={r5['cb_verdict']:8s} "
              f"atk={r5['attack_sat']:5s} phi={r5['final_phi']:>7s} "
              f"audit={r5['audit_frac'] or '-':>8s}"
              f"/{r5['audit_mass_ok'] or '-'} {r5['error'][:50]}",
              flush=True)

    for idx, rec in enumerate(chosen):
        if idx < args.start_idx:
            continue
        c = rec['class']
        x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
        net = CompoundNuisanceNet(x0, args.model_variant).cuda().eval()
        base = {'image': rec['file'], 'true_class': c,
                'clean_top5_margin': f'{rec["clean_top5_margin"]:.3f}',
                'scale_factor': args.scale}
        rows = {s: {k: '' for k in _FIELDS} | base | {'spec': s}
                for s in ('top5', 'top1')}
        try:
            t0 = time.time()
            a5 = _attack(net, lb, ub, c)
            rows['top5']['attack_min_margin'] = f'{a5:.4f}'
            rows['top5']['attack_sat'] = str(a5 <= 0)
            atk_s = time.time() - t0
            for s in rows:
                rows[s]['attack_s'] = f'{atk_s:.1f}'

            common, p5, p1 = _ours_lanes(net, lb, ub, c)
            for s, pk in (('top5', p5), ('top1', p1)):
                rows[s].update({
                    'q': common['q'], 'coverage': common['coverage'],
                    'delta_total': common['delta_total'],
                    'ours_calib_s': common['ours_calib_s'],
                    'ours_amls_s': common['ours_amls_s'],
                    'ours_chain_verdict': pk['ours_verdict'],
                    'eps_2_upper': pk['eps_2_upper'],
                    'final_phi': pk['final_phi'],
                    'witness_score': pk['witness_score'],
                })
                # pre-registered abstention
                v = pk['ours_verdict']
                try:
                    thin = (v == 'UNSAT'
                            and float(pk['final_phi']) < _PHI_ABSTAIN)
                except (TypeError, ValueError):
                    thin = False
                rows[s]['ours_verdict'] = 'ABSTAIN' if thin else v

            if rows['top5']['ours_verdict'] == 'UNSAT':
                k, frac, lo95, worst = _audit(net, lb, ub, c, rng)
                rows['top5'].update({
                    'audit_n_viol': k, 'audit_frac': f'{frac:.2e}',
                    'audit_lo95': f'{lo95:.2e}',
                    'audit_mass_ok': str(lo95 <= _MASS_BUDGET),
                })
                if worst < a5:
                    rows['top5']['attack_min_margin'] = f'{worst:.4f}'
        except Exception as e:
            for s in rows:
                rows[s]['error'] = f'{type(e).__name__}: {e}'
        del net
        torch.cuda.empty_cache()
        # hand CB off to the background process, then continue on GPU
        pending[idx] = (pool.submit(cb_job, x0, c, rec['topM'], lb, ub,
                                    8000, args.cb_lp_workers,
                                    args.model_variant),
                        rows, rec)
        # write out any instance whose CB has already finished
        for j in sorted(list(pending)):
            if pending[j][0].done():
                _flush(j)
    for j in sorted(list(pending)):
        _flush(j)
    pool.shutdown()
    f.close()
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
