"""Stage-0 screen: is there a top-5 / L-infinity window on ResNet-50?

Question: does a window exist where (a) CB cannot certify top-5,
(b) a real top-5 attack finds nothing, (c) our reach set would
certify? Same instrument that killed CLIP / superclass / DETR.

CB has TWO independent sources of looseness on a top-5 spec:

  (1) CONVEXITY. Lossy only if the reach set is non-convex in the
      spec directions. Under uniform L-inf sampling the logit cloud
      is ~ y(x0) + J.delta = near-ellipsoidal (CLT over 150k coords),
      i.e. nearly convex -> this source may contribute ~nothing here
      (unlike geometric orbits, which are curved low-dim manifolds).
  (2) THE INFLATION BOX. CB's set is conv(S) (+) prod_k[-sig_k,sig_k].
      That Minkowski term is a PRODUCT set: it grants every competitor
      its full sig_k simultaneously and independently, though real
      residuals are strongly correlated. Costs 1 sigma on a single-
      halfspace spec (we pay it too); costs ~5 independent sigmas on
      a 5-way joint spec. Pure product-set artifact — present under
      ANY perturbation model. THIS is the mechanism that can still
      open a gap under L-inf, and it is what this screen measures.

Per-coordinate reachable ranges are identical for box and hull (max
of a linear functional over a hull = max over its vertices), so

    n_bad(sig) = #{ j != c : ub_j + sig_j >= lb_c - sig_c }

is exact for the box variant at inflation sig, and MONOTONE in sig.
n_bad(0) is therefore only a LOWER bound on the inflated count —
certifying at sig = 0 implies nothing. We report n_bad at sig = 0 and
at a cheaply-estimated sig from a mini CB calibration (PCA-32 + hull
+ conformal, reduced m), which is what decides the cell.

Attack lane is a PROPER top-5 attack: PGD minimizing
(y_c - 5th-largest competitor), which is the joint objective, not a
top-1 objective (falsifier-blindness lesson).

Ours-proxy: the 0.1% quantile of the sampled top-5 margin — the
region our certificate must clear. Positive with slack => plausible
certification; the real pipeline decides later.

Images span the FULL margin range (not only the frontier) so we can
see where the window sits vs. where icicles live.

Usage:
  python -m examples.FlowConformal.experiments.exp9_top5.linf_top5_screen \
      [--n-images 10] [--eps 0.5,1,2,4] [--n-samples 2000]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    SAMPLE_IMAGES_DIR, load_manifest, load_network, preprocess_image,
)
from examples.FlowConformal.experiments.exp9_top5._affine import (
    top5_margin,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47

_FIELDS = ['image', 'true_class', 'clean_top5_margin', 'eps_255',
           'n_bad_sigma0', 'sigma_med', 'n_bad_sigma', 'cb_fails',
           'sample_min_margin', 'ours_q001', 'attack_min_margin',
           'attack_sat', 'window', 'wall_s']


def _mini_cb_sigma(Y, pca_k=32, m_cal=800, seed=_SEED):
    """Cheap estimate of CB's per-dimension inflation sigma_k on this
    logit cloud: n2v's own PCA + clipping-block + conformal path at
    reduced m. Same estimator as the full lane, fewer samples."""
    from n2v.probabilistic.conformal import conformal_inference
    from n2v.probabilistic.dimensionality.deflation_pca import DeflationPCA
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )
    Y = np.asarray(Y, dtype=np.float64)
    n_tr = min(len(Y) // 2, 800)
    Y_tr, Y_ca = Y[:n_tr], Y[n_tr:n_tr + m_cal]
    if len(Y_ca) < 50:
        return None
    pca = DeflationPCA(n_components=pca_k, verbose=False)
    Z_tr = pca.fit_transform(Y_tr)
    surr = BatchedClippingBlockSurrogate(batch_size=1000, verbose=False,
                                         n_workers=16)
    surr.fit(Z_tr)
    P_ca = pca.inverse_transform(surr.predict(pca.transform(Y_ca)))
    P_tr = pca.inverse_transform(surr.predict(Z_tr))
    g = conformal_inference(
        training_errors=Y_tr - P_tr, calibration_errors=Y_ca - P_ca,
        m=len(Y_ca), ell=len(Y_ca) - 1, epsilon=0.001)
    return np.asarray(g.inflation).flatten()


def mini_cb_verdict(Y, c, topM, pca_k=32, m_cal=800, seed=_SEED,
                    n_workers=16):
    """FAST CB screen using CB's REAL hull LP — use this, not n_bad.

    ⚠ The ``n_bad_sigma > 4`` check elsewhere in this file is a
    SAMPLE-BOX proxy: it takes max(y_j) and min(y_c) over the cloud
    INDEPENDENTLY, so it declares CB broken whenever the coordinate
    ranges overlap. CB's actual test (cb_paper_lane._subset_feasible_sigma)
    is an LP over hull weights that COUPLES the coordinates. Measured
    on real clouds the proxy over-predicts CB failure by ~3x — it is
    why the compound screen forecast a 60% gap and the full run gave
    24%. Any screen that decides GO/NO-GO must use this function.

    Returns (sigma_median_over_probe_cols, top1_fail, top5_fail).
    """
    import itertools

    from n2v.probabilistic.conformal import conformal_inference
    from n2v.probabilistic.dimensionality.deflation_pca import DeflationPCA
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )

    from examples.FlowConformal.experiments.exp9_top5.cb_paper_lane import (
        _subset_feasible_sigma,
    )

    Y = np.asarray(Y, dtype=np.float64)
    n_tr = min(len(Y) // 2, 800)
    Y_tr, Y_ca = Y[:n_tr], Y[n_tr:n_tr + m_cal]
    if len(Y_ca) < 50:
        return None, None, None
    pca = DeflationPCA(n_components=pca_k, verbose=False)
    Z_tr = pca.fit_transform(Y_tr)
    surr = BatchedClippingBlockSurrogate(batch_size=1000, verbose=False,
                                         n_workers=n_workers)
    surr.fit(Z_tr)
    P_ca = pca.inverse_transform(surr.predict(pca.transform(Y_ca)))
    P_tr = pca.inverse_transform(surr.predict(Z_tr))
    g = conformal_inference(
        training_errors=Y_tr - P_tr, calibration_errors=Y_ca - P_ca,
        m=len(Y_ca), ell=len(Y_ca) - 1, epsilon=0.001)
    sigma = np.asarray(g.inflation).flatten()

    cols = [c] + list(topM)
    D = Z_tr @ pca.components_[:, cols] + pca.mean_[cols]
    sig_cols = sigma[cols]
    top1_fail = any(_subset_feasible_sigma(D, sig_cols, 0, [j])
                    for j in range(1, len(cols)))
    order = sorted(range(1, len(cols)), key=lambda j: -D[:, j].mean())
    top5_fail = any(
        _subset_feasible_sigma(D, sig_cols, 0, list(sub))
        for sub in itertools.combinations(order, 5))
    return float(np.median(sig_cols)), top1_fail, top5_fail


def _top5_attack(net, x0, eps, c, steps=50, restarts=5):
    """PGD on the joint top-5 objective inside the L-inf ball."""
    x0_t = torch.as_tensor(x0, dtype=torch.float32,
                           device='cuda').unsqueeze(0)
    best = float('inf')
    for r in range(restarts):
        g = torch.Generator(device='cuda').manual_seed(_SEED + r)
        d = (torch.rand(x0_t.shape, generator=g, device='cuda')
             * 2 - 1) * eps
        d = d.detach().requires_grad_(True)
        for _ in range(steps):
            x = (x0_t + d).clamp(0, 1)
            m = top5_margin(net(x), c).min()
            grad = torch.autograd.grad(m, d)[0]
            with torch.no_grad():
                d -= (eps / 4) * grad.sign()
                d.clamp_(-eps, eps)
        with torch.no_grad():
            best = min(best, float(top5_margin(
                net((x0_t + d).clamp(0, 1)), c).min()))
        if best <= 0:
            break
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=10)
    p.add_argument('--eps', type=str, default='0.5,1,2,4')
    p.add_argument('--n-samples', type=int, default=2000)
    p.add_argument('--model-variant', type=str, default='vanilla')
    p.add_argument('--out', type=str, default='linf_top5_screen.csv')
    args = p.parse_args()
    eps_list = [float(e) for e in args.eps.split(',')]

    man = load_manifest(args.model_variant)
    recs = [man['images'][i] for i in man['permutation']
            if man['images'][i]['correct']]
    net = load_network(args.model_variant).cuda().eval()

    # rank by clean top-5 margin, then take an EVEN SPREAD across the
    # whole range (frontier .. comfortable), not just the frontier
    scored = []
    with torch.no_grad():
        for rec in recs[:200]:
            x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
            y = net(torch.as_tensor(x0, device='cuda').unsqueeze(0))
            m5 = float(top5_margin(y, rec['class_idx'])[0])
            if m5 > 0:
                scored.append((m5, rec, x0))
    scored.sort(key=lambda t: t[0])
    idxs = np.linspace(0, len(scored) - 1, args.n_images).astype(int)
    chosen = [scored[i] for i in idxs]
    print(f'{len(scored)} eligible; margins '
          f'{chosen[0][0]:.2f} .. {chosen[-1][0]:.2f}', flush=True)

    _OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(_SEED)
    out_csv = _OUT / args.out
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for m5, rec, x0 in chosen:
            c = rec['class_idx']
            for e255 in eps_list:
                import time
                t0 = time.time()
                eps = e255 / 255.0
                X = np.clip(x0[None, :] + rng.uniform(
                    -eps, eps, size=(args.n_samples, x0.size)
                ).astype(np.float32), 0, 1)
                Y = []
                with torch.no_grad():
                    for s in range(0, len(X), 64):
                        Y.append(net(torch.as_tensor(
                            X[s:s + 64], device='cuda'
                        ).reshape(-1, 3, 224, 224)).cpu())
                Y = torch.cat(Y)
                marg = top5_margin(Y, c).numpy()
                Yn = Y.numpy().astype(np.float64)
                lb, ub = Yn.min(axis=0), Yn.max(axis=0)
                n_bad = int((np.delete(ub, c) >= lb[c]).sum())
                sig = _mini_cb_sigma(Yn)
                if sig is None:
                    n_bad_s, sig_med = -1, float('nan')
                else:
                    n_bad_s = int(((np.delete(ub, c) + np.delete(sig, c))
                                   >= (lb[c] - sig[c])).sum())
                    sig_med = float(np.median(sig))
                atk = _top5_attack(net, x0, eps, c)
                q001 = float(np.quantile(marg, 0.001))
                cb_fails = n_bad_s > 4       # box variant, exact at sig
                window = bool(cb_fails and atk > 0 and q001 > 0)
                row = {
                    'image': rec['file'], 'true_class': c,
                    'clean_top5_margin': f'{m5:.3f}',
                    'eps_255': e255, 'n_bad_sigma0': n_bad,
                    'sigma_med': f'{sig_med:.4f}',
                    'n_bad_sigma': n_bad_s,
                    'cb_fails': str(cb_fails),
                    'sample_min_margin': f'{marg.min():.3f}',
                    'ours_q001': f'{q001:.3f}',
                    'attack_min_margin': f'{atk:.3f}',
                    'attack_sat': str(atk <= 0),
                    'window': str(window),
                    'wall_s': f'{time.time() - t0:.1f}',
                }
                w.writerow(row)
                f.flush()
                print(f"{rec['file'][:24]:24s} m5={m5:5.2f} e={e255}/255: "
                      f"nbad0={n_bad:3d} sig={sig_med:5.2f} "
                      f"nbadS={n_bad_s:3d} atk={atk:7.3f} q001={q001:6.3f} "
                      f"{'WINDOW' if window else ''}", flush=True)
    print(f'wrote {out_csv}')


if __name__ == '__main__':
    main()
