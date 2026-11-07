"""Stage A for the top-5/affine Tier-1 experiment (Plan v3, amended).

Full-pipeline head-to-head on the 12 screen-selected images x 2 boxes
(R10S5T5 pre-registered, R5S2T2 screen-informed), three lanes per
instance, both specs (top-5 = headline, top-1 = Stage D tie check):

  OURS   one calibration per (image, box) at the exp5 ResNet-50
         operating point (base flow, n_train=10k, 2k epochs, alpha=1e-3,
         m=8000, ell=7999), then two bounded-AMLS chains against the
         same (flow, q): top-5 via the callable order-statistic phi
         (amls_bounded_estimate_phi_mass), top-1 via the native union
         path. UNSAT gate identical to the pipeline: no witness AND
         eps_2_upper <= 1e-3.
  CB     repo Clipping-Block+PCA box (m=2500, pca=32 — m-insensitivity
         established on the robust-R50 frontier), closed-form spec
         checks on the calibrated box over ALL 999 competitors; plus a
         tighter hull(+)ball variant (500-vertex hull, subset-LP over
         M=12 confusables). Hull certifications are lower bounds on CB
         failures (subset hull + M truncation are both pro-CB).
  ATTACK dense 9x5x5x5 theta-grid + PGD (3 restarts x 25 steps) on each
         spec margin. attack_sat => verdict SAT for every method.

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.stageA_run \
      [--boxes R10S5T5,R5S2T2] [--start-idx 0] [--only-image NAME]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, preprocess_image,
)
from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    make_argmax_spec,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    AffineParamResNet50, param_box, top5_margin,
)
from examples.FlowConformal.experiments.exp9_top5.top5_screen import (
    hull_linf_distance, parse_box, subset_feasible,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_M_CB = 2500
_PCA_CB = 32
_M_HULL_VERT = 500
_M_CONF = 12
_ALPHA = 0.001

_FIELDS = [
    'image', 'true_class', 'box', 'spec',
    # attack lane
    'attack_min_margin', 'attack_sat',
    # ours lane
    'ours_verdict', 'q', 'coverage', 'delta_1', 'delta_total',
    'eps_2_upper', 'detected_unsafe', 'final_phi', 'levels_used',
    'witness_score',
    # cb lanes
    'cb_verdict', 'cb_n_bad', 'cb_margin',
    'cb_hull_verdict', 'cb_hull_q', 'cb_hull_first_bad',
    # timing
    'ours_calib_s', 'ours_amls_s', 'cb_s', 'attack_s', 'error',
]


def top1_margin(y: torch.Tensor, c: int) -> torch.Tensor:
    comp = torch.cat([y[:, :c], y[:, c + 1:]], dim=1)
    return y[:, c] - comp.max(dim=1).values


def _grid_attack(net, lb, ub, margin_fn):
    axes = [np.linspace(lb[i], ub[i], n) for i, n in enumerate((9, 5, 5, 5))]
    G = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 4)
    worst = float('inf')
    with torch.no_grad():
        for s in range(0, len(G), 256):
            th = torch.as_tensor(G[s:s + 256], dtype=torch.float32,
                                 device='cuda')
            worst = min(worst, float(margin_fn(net(th)).min()))
    return worst


def _pgd_attack(net, lb, ub, margin_fn, steps=25, restarts=3):
    lb_t = torch.as_tensor(lb, dtype=torch.float32, device='cuda')
    ub_t = torch.as_tensor(ub, dtype=torch.float32, device='cuda')
    best = float('inf')
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(_SEED + r)
        th = lb_t + (ub_t - lb_t) * torch.rand((8, 4), generator=g,
                                               device='cuda')
        th = th.detach().requires_grad_(True)
        lr = float((ub_t - lb_t).max()) / 8
        for _ in range(steps):
            m = margin_fn(net(th.clamp(lb_t, ub_t))).min()
            grad = torch.autograd.grad(m, th)[0]
            with torch.no_grad():
                th -= lr * grad.sign()
                th.clamp_(lb_t, ub_t)
        with torch.no_grad():
            best = min(best, float(margin_fn(net(th.clamp(lb_t, ub_t))
                                             ).min()))
        if best <= 0:
            break
    return best


def _cb_box_lane(net, lb, ub, c):
    """Repo CB+PCA calibrated box; closed-form top-1/top-5 checks."""
    from examples.FlowConformal.experiments.baselines._common import (
        torch_callable,
    )
    from n2v.probabilistic.verify import verify
    from n2v.sets.box import Box

    model_fn = torch_callable(net, batch_size=256)
    pbox = verify(
        model=model_fn,
        input_set=Box(np.asarray(lb).flatten(), np.asarray(ub).flatten()),
        m=_M_CB, ell=_M_CB - 1,
        epsilon=_ALPHA,
        surrogate='clipping_block',
        pca_components=_PCA_CB,
        seed=_SEED,
        verbose=False,
        surrogate_n_workers=16,
    )
    blb = np.asarray(pbox.lb).flatten()
    bub = np.asarray(pbox.ub).flatten()
    bad = np.delete(bub, c) >= blb[c]          # competitor can reach y_c
    n_bad = int(bad.sum())
    # top-5 margin of the box: y_c floor minus 5th-largest competitor
    # ceiling (certifies iff > 0 iff n_bad <= 4).
    comp_ub = np.sort(np.delete(bub, c))[::-1]
    margin5 = float(blb[c] - comp_ub[4])
    return blb, bub, n_bad, margin5


def _cb_hull_lane(net, lb, ub, c, topM, rng):
    """Tighter CB variant: conv(S500)(+)B_inf(q) subset-LP on the
    [c]+topM probe columns; q = max holdout hull-distance (m=2500
    total, 500 hull vertices, rest of trainfold unused; holdout 625).
    Returns (q, top1_fail, top5_fail, first_bad_subset)."""
    th = rng.uniform(lb, ub, size=(_M_CB, 4)).astype(np.float32)
    Y = []
    with torch.no_grad():
        for s in range(0, len(th), 256):
            Y.append(net(torch.as_tensor(th[s:s + 256],
                                         device='cuda')).cpu())
    Y = torch.cat(Y).numpy().astype(np.float64)
    probe_cols = [c] + topM
    S = Y[:, probe_cols]
    n_hold = _M_CB // 4
    Z_ho, Z_pool = S[:n_hold], S[n_hold:]
    Z_tr = Z_pool[:_M_HULL_VERT]
    q = float(max(hull_linf_distance(Z_tr, z) for z in Z_ho))
    # top-1: any single competitor column reaches column 0 (= class c)
    top1_fail = any(subset_feasible(Z_tr, q, 0, [j])
                    for j in range(1, _M_CONF + 1))
    order = sorted(range(1, _M_CONF + 1), key=lambda j: -Z_tr[:, j].mean())
    top5_fail, first_bad = False, ''
    for sub in itertools.combinations(order, 5):
        if subset_feasible(Z_tr, q, 0, list(sub)):
            top5_fail, first_bad = True, str(sub)
            break
    return q, top1_fail, top5_fail, first_bad


def _ours_lanes(net, lb, ub, c, forward_batch_size=256, n_classes=1000,
                seed=_SEED):
    """One calibration, two AMLS chains (top-5 callable phi, top-1
    native union). Returns calib summary + per-spec results."""
    from n2v.probabilistic.flow.amls_bounded import (
        amls_bounded_certify_spec_union,
        amls_bounded_estimate_phi_mass,
    )
    from n2v.probabilistic.verify_flow import _calibrate_flow_for_spec

    t0 = time.time()
    calib = _calibrate_flow_for_spec(
        net, np.asarray(lb, dtype=np.float64),
        np.asarray(ub, dtype=np.float64),
        make_argmax_spec(c, n_classes=n_classes),
        alpha=_ALPHA, m=8000, ell=7999,
        n_train=10_000, flow_epochs=2_000,
        flow_config='base', seed=seed,
        forward_batch_size=forward_batch_size,
    )
    calib_s = time.time() - t0

    flow = calib['flow']
    q = calib['q']
    mean = calib['y_mean'].detach().clone()
    std = calib['y_std'].detach().clone()

    def phi_top5_whitened(y_w):
        y = y_w * std.to(y_w.device) + mean.to(y_w.device)
        return top5_margin(y, c)

    amls_kw = dict(
        q=q, n_samples_per_level=2_000, quantile=0.1, max_levels=30,
        n_mcmc_steps=10, mcmc_step_size=0.3, beta=0.001, seed=seed,
    )
    t1 = time.time()
    r5 = amls_bounded_estimate_phi_mass(
        flow, phi_top5_whitened, calib['output_dim'], **amls_kw)
    spec_res = amls_bounded_certify_spec_union(
        flow, calib['whitened_groups'], eps_2_target=_ALPHA, **amls_kw)
    amls_s = time.time() - t1

    delta_1 = calib['delta_1']
    delta_total = delta_1 * (1.0 - 0.001)

    score_fn = calib['base_score_fn']

    def _witness_score(worst_y):
        """Latent norm of the reported worst point — the in-ball audit.
        With in-ball best tracking this must be <= q whenever the
        tracker improved on level 0; > q would flag a regression."""
        if worst_y is None:
            return None
        try:
            yw = torch.as_tensor(np.asarray(worst_y), dtype=torch.float32
                                 ).reshape(1, -1)
            return float(score_fn(yw)[0])
        except Exception:
            return None

    def _pack(detected, eps_upper, final_phi, levels, w_score):
        unsat = (not detected) and (eps_upper <= _ALPHA)
        return {
            'ours_verdict': 'UNSAT' if unsat else
                            ('SAT_WITNESS' if detected else 'UNKNOWN'),
            'eps_2_upper': f'{eps_upper:.4e}',
            'detected_unsafe': str(detected),
            'final_phi': f'{final_phi:.4f}' if final_phi is not None else '',
            'levels_used': str(levels),
            'witness_score': f'{w_score:.4f}' if w_score is not None else '',
        }

    top5_pack = _pack(r5.detected_unsafe, r5.pi_upper, r5.final_phi,
                      r5.levels_used, _witness_score(r5.worst_y))
    r1_all = [r for grp in spec_res.per_hs_results for r in grp]
    lvls1 = max((r.levels_used for r in r1_all), default=0)
    r1_worst = min(r1_all, key=lambda r: r.final_phi, default=None)
    top1_pack = _pack(
        spec_res.detected_any, spec_res.eps_2_upper,
        r1_worst.final_phi if r1_worst else None, lvls1,
        _witness_score(r1_worst.worst_y) if r1_worst is not None else None)
    # keep the native gate authoritative for the union path
    top1_pack['ours_verdict'] = (
        'UNSAT' if spec_res.unsat_certified else
        ('SAT_WITNESS' if spec_res.detected_any else 'UNKNOWN'))

    common = {
        'q': f'{q:.5f}',
        'coverage': f"{calib['coverage_empirical']:.4f}",
        'delta_1': f'{delta_1:.6f}',
        'delta_total': f'{delta_total:.6f}',
        'ours_calib_s': f'{calib_s:.1f}',
        'ours_amls_s': f'{amls_s:.1f}',
    }
    return common, top5_pack, top1_pack


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--boxes', type=str, default='R10S5T5,R5S2T2')
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--only-image', type=str, default=None)
    p.add_argument('--out', type=str, default='stageA_results.csv')
    p.add_argument('--instances-json', type=str,
                   default='top5_instances.json')
    args = p.parse_args()
    boxes = args.boxes.split(',')

    instances = json.loads(
        (_OUT / args.instances_json).read_text())
    if args.only_image:
        instances = [r for r in instances if args.only_image in r['file']]

    out_csv = _OUT / args.out
    new_file = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new_file:
        w.writeheader()
        f.flush()

    rng = np.random.default_rng(_SEED + 777)
    idx = -1
    for rec in instances:
        c, topM = rec['class'], rec['topM']
        x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
        net = AffineParamResNet50(x0).cuda().eval()
        for tag in boxes:
            idx += 1
            if idx < args.start_idx:
                continue
            lb, ub = parse_box(tag)
            base = {'image': rec['file'], 'true_class': c, 'box': tag}
            rows = {s: {k: '' for k in _FIELDS} | base | {'spec': s}
                    for s in ('top5', 'top1')}
            try:
                # ---- attack lane (both specs) ----
                t0 = time.time()
                for s, mfn in (('top5', lambda y: top5_margin(y, c)),
                               ('top1', lambda y: top1_margin(y, c))):
                    amin = min(_grid_attack(net, lb, ub, mfn),
                               _pgd_attack(net, lb, ub, mfn))
                    rows[s]['attack_min_margin'] = f'{amin:.4f}'
                    rows[s]['attack_sat'] = str(amin <= 0)
                atk_s = time.time() - t0
                for s in rows:
                    rows[s]['attack_s'] = f'{atk_s:.1f}'

                # ---- ours lane ----
                common, p5, p1 = _ours_lanes(net, lb, ub, c)
                rows['top5'].update(common | p5)
                rows['top1'].update(common | p1)

                # ---- CB lanes ----
                t2 = time.time()
                blb, bub, n_bad, margin5 = _cb_box_lane(net, lb, ub, c)
                hq, h1_fail, h5_fail, h_bad = _cb_hull_lane(
                    net, lb, ub, c, topM, rng)
                cb_s = time.time() - t2
                rows['top5'].update({
                    'cb_verdict': 'UNSAT' if n_bad <= 4 else 'UNKNOWN',
                    'cb_n_bad': str(n_bad), 'cb_margin': f'{margin5:.4f}',
                    'cb_hull_verdict': 'UNKNOWN' if h5_fail else 'UNSAT',
                    'cb_hull_q': f'{hq:.5f}', 'cb_hull_first_bad': h_bad,
                    'cb_s': f'{cb_s:.1f}',
                })
                rows['top1'].update({
                    'cb_verdict': 'UNSAT' if n_bad == 0 else 'UNKNOWN',
                    'cb_n_bad': str(n_bad),
                    'cb_margin': f'{float(blb[c] - np.delete(bub, c).max()):.4f}',
                    'cb_hull_verdict': 'UNKNOWN' if h1_fail else 'UNSAT',
                    'cb_hull_q': f'{hq:.5f}',
                    'cb_s': f'{cb_s:.1f}',
                })
            except Exception as e:
                for s in rows:
                    rows[s]['error'] = f'{type(e).__name__}: {e}'
            for s in ('top5', 'top1'):
                w.writerow(rows[s])
            f.flush()
            print(f"{rec['file']} {tag}: "
                  f"ours5={rows['top5']['ours_verdict']} "
                  f"cb5={rows['top5']['cb_verdict']}"
                  f"/{rows['top5']['cb_hull_verdict']} "
                  f"atk5={rows['top5']['attack_sat']} | "
                  f"ours1={rows['top1']['ours_verdict']} "
                  f"cb1={rows['top1']['cb_verdict']} "
                  f"atk1={rows['top1']['attack_sat']} "
                  f"{rows['top5']['error'][:60]}", flush=True)
        del net
        torch.cuda.empty_cache()
    f.close()
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
