"""CB exactly as proposed (arXiv:2509.11838) and implemented in n2v,
with the top-5 spec check the repo checker cannot express.

Pipeline per instance — every fitted object is n2v's own:
  1. n_train = m//2 fresh theta samples -> DeflationPCA(k=32) fit.
  2. BatchedClippingBlockSurrogate fit on reduced training outputs
     (hull vertices in reduced space).
  3. m fresh calibration samples; full-space errors
     f(x) - decode(hull_project(encode(f(x)))) for calib AND training
     (PCA residual included, per verify.py Step 5 / Paper 2 §3.2).
  4. conformal_inference(m, ell, eps) -> per-dimension inflation
     sigma_k = tau_k * R_ell  (n2v's conformal.py).
Certified set: decode(conv(V)) (+) prod_k [-sigma_k, +sigma_k].
Top-5 check: decoded probe coordinates of each vertex give
D = V @ A[:, cols] + mu[cols]  (t, 13), so feasibility of a 5-subset is
the standard LP over (alpha, e) with per-column e-bounds sigma[cols].
CB certifies top-5 iff NO 5-subset of the top-12 confusables is
feasible (ordered, early-exit; M=12 truncation is pro-CB).

Test mode (default): the 12 pilot images at R5S2T2, head-to-head
against the banked ours verdicts from stageA_results.csv.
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
from scipy.optimize import linprog

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    AffineParamResNet50,
)
from examples.FlowConformal.experiments.exp9_top5.top5_screen import (
    parse_box,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_M_CONF = 12

_FIELDS = ['image', 'true_class', 'box', 'm', 'ell', 'pca_k',
           'confidence', 'R_ell', 'sigma_med_probe', 'n_bad_box',
           'cb_top5_verdict', 'cb_top1_verdict', 'first_bad_subset',
           'n_subsets_checked', 'fit_s', 'calib_s', 'check_s', 'error']


def _forward_np(net, th, batch=256):
    outs = []
    with torch.no_grad():
        for s in range(0, len(th), batch):
            outs.append(net(torch.as_tensor(
                th[s:s + batch], device='cuda')).cpu().numpy())
    return np.concatenate(outs).astype(np.float64)


def _subset_feasible_sigma(D, sigma_cols, c_col, subset_cols):
    """Exists alpha (hull weights) + e (|e_k| <= sigma_k) with
    D_j·alpha + e_j >= D_c·alpha + e_c for all j in subset."""
    t, K = D.shape
    A_ub, b_ub = [], []
    for j in subset_cols:
        row = np.zeros(t + K)
        row[:t] = D[:, c_col] - D[:, j]
        row[t + c_col] = 1.0
        row[t + j] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)
    A_eq = np.zeros((1, t + K))
    A_eq[0, :t] = 1.0
    bounds = [(0, None)] * t + [(-s, s) for s in sigma_cols]
    r = linprog(np.zeros(t + K), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                A_eq=A_eq, b_eq=[1.0], bounds=bounds, method='highs')
    return r.status == 0


def cb_paper_verdict(net, lb, ub, c, topM, *, m=8000, ell=None,
                     eps=0.001, pca_k=32, seed=_SEED, n_workers=16):
    """Returns a result dict. All fitting/calibration via n2v objects."""
    from n2v.probabilistic.conformal import conformal_inference
    from n2v.probabilistic.dimensionality.deflation_pca import DeflationPCA
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )

    ell = ell if ell is not None else m - 1
    rng = np.random.default_rng(seed)
    n_train = m // 2

    t0 = time.time()
    dim = len(np.asarray(lb).flatten())
    th_tr = rng.uniform(lb, ub, size=(n_train, dim)).astype(np.float32)
    Y_tr = _forward_np(net, th_tr)
    pca = DeflationPCA(n_components=pca_k, verbose=False)
    Z_tr = pca.fit_transform(Y_tr)
    surr = BatchedClippingBlockSurrogate(
        batch_size=1000, verbose=False, n_workers=n_workers)
    surr.fit(Z_tr)
    fit_s = time.time() - t0

    t1 = time.time()
    th_ca = rng.uniform(lb, ub, size=(m, dim)).astype(np.float32)
    Y_ca = _forward_np(net, th_ca)
    Z_ca = pca.transform(Y_ca)
    P_ca = pca.inverse_transform(surr.predict(Z_ca))
    calib_errors = Y_ca - P_ca
    P_tr = pca.inverse_transform(surr.predict(Z_tr))
    training_errors = Y_tr - P_tr
    g = conformal_inference(
        training_errors=training_errors, calibration_errors=calib_errors,
        m=m, ell=ell, epsilon=eps)
    sigma = g.inflation.flatten()          # (1000,) per-dim inflation
    calib_s = time.time() - t1

    t2 = time.time()
    cols = [c] + list(topM)
    A = pca.components_                     # (k, n)
    D = Z_tr @ A[:, cols] + pca.mean_[cols]  # decoded probe coords (t,13)
    sig_cols = sigma[cols]
    # top-1: any single confusable overtakes (M=12 truncation)
    top1_fail = any(
        _subset_feasible_sigma(D, sig_cols, 0, [j])
        for j in range(1, len(cols)))
    order = sorted(range(1, len(cols)), key=lambda j: -D[:, j].mean())
    top5_fail, first_bad, checked = False, '', 0
    for sub in itertools.combinations(order, 5):
        checked += 1
        if _subset_feasible_sigma(D, sig_cols, 0, list(sub)):
            top5_fail, first_bad = True, str(sub)
            break
    check_s = time.time() - t2

    # repo box-reduction verdict for reference (full-space box + sigma),
    # mirroring verify.py's _inverse_transform_bounds interval arithmetic
    blb_r, bub_r = surr.get_bounds()
    A_full, mu = pca.components_, pca.mean_
    lo_terms = np.minimum(blb_r[:, None] * A_full, bub_r[:, None] * A_full)
    hi_terms = np.maximum(blb_r[:, None] * A_full, bub_r[:, None] * A_full)
    lo = mu + lo_terms.sum(axis=0) - sigma
    hi = mu + hi_terms.sum(axis=0) + sigma
    n_bad_box = int((np.delete(hi, c) >= lo[c]).sum())

    return {
        'm': m, 'ell': ell, 'pca_k': pca_k,
        'confidence': f'{g.confidence:.4f}',
        'R_ell': f'{g.threshold:.5f}',
        'sigma_med_probe': f'{np.median(sig_cols):.4f}',
        'n_bad_box': str(n_bad_box),
        'cb_top5_verdict': 'UNKNOWN' if top5_fail else 'UNSAT',
        'cb_top1_verdict': 'UNKNOWN' if top1_fail else 'UNSAT',
        'first_bad_subset': first_bad,
        'n_subsets_checked': str(checked),
        'fit_s': f'{fit_s:.1f}', 'calib_s': f'{calib_s:.1f}',
        'check_s': f'{check_s:.1f}',
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--box', type=str, default='R5S2T2')
    p.add_argument('--instances-json', type=str,
                   default='top5_instances.json')
    p.add_argument('--out', type=str, default='cb_paper_test.csv')
    p.add_argument('--m', type=int, default=8000)
    args = p.parse_args()

    instances = json.loads((_OUT / args.instances_json).read_text())
    lb, ub = parse_box(args.box)

    out_csv = _OUT / args.out
    new_file = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new_file:
        w.writeheader()
        f.flush()

    for rec in instances:
        c = rec['class']
        x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
        net = AffineParamResNet50(x0).cuda().eval()
        row = {k: '' for k in _FIELDS}
        row.update({'image': rec['file'], 'true_class': c,
                    'box': args.box})
        try:
            row.update(cb_paper_verdict(net, lb, ub, c, rec['topM'],
                                        m=args.m))
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'
        w.writerow(row)
        f.flush()
        print(f"{rec['file'][:32]} {args.box}: "
              f"cb5={row['cb_top5_verdict']} cb1={row['cb_top1_verdict']} "
              f"R={row['R_ell']} boxbad={row['n_bad_box']} "
              f"t={row['fit_s']}/{row['calib_s']}/{row['check_s']} "
              f"{row['error'][:60]}", flush=True)
        del net
        torch.cuda.empty_cache()
    f.close()
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
