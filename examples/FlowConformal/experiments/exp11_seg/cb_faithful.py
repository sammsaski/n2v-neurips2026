"""CB-as-released: full-field lane at their exact CamVid operating point.

Post-audit faithful reimplementation of Hashemi et al.'s released
pipeline (SSN_Reach_CLP_Surrogate), replacing the k=32 / train-union-
calib tau conventions of main_run.cb_their_protocol with their
main_e_All / main_N_perturbed_Select config verbatim:

  Nt = 2100 training draws in 14 chunks of 150. Directions from
  chunk 0 (N_dir = 150) via their adaptive stop rule: keep extracting
  principal directions until std_i <= std_1 / 100, KEEPING the
  triggering direction (Direction_training.py:105-111). Center C =
  mean over all 2100. Hull = chunks 8-13 (900 vertices), CLP LP in
  reduced space. Per-coordinate tau = max |residual| of the held-out
  chunks 0-7 (1200 points projected onto the hull), absolute floor
  1e-5 (their threshold_normal) — train-only, calibration never
  enters tau. m = 8000 streamed calibration, ell = 7999, sigma =
  tau * R_ell. Algorithm-2 verdicts at the same 96-point interior
  lattice as main_run (bounds of the decoded hull vertices +- sigma).

Directions are computed as the exact deflation fixed point via the
t x t Gram eigendecomposition — their minibatch SGD approximates the
same fixed point; exact is deterministic and generous to CB.

Darkening arm uses the paper's box [0, x_c - 5/255] (Sam's ruling:
paper semantics over released-code semantics).

RAM: holds the (Nt, 8.3M) float32 training-field matrix (~70 GB at
Nt=2100) plus transient ~7 GB decode chunks. Do not co-schedule two
cells, or a cell alongside pilot_shared_pca stage 1 (~132 GB).

Usage:
  python -m examples.FlowConformal.experiments.exp11_seg.cb_faithful \
      [--arm photometric|darkening|both] [--n-images 25] \
      [--start-idx 0] [--nt 2100] [--m 8000] [--out cb_faithful.csv]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp11_seg._camvid import (
    CamVidNuisanceNet, family_box, find_test_images, load_bisenet,
    load_image,
)
from examples.FlowConformal.experiments.exp11_seg.pilot import (
    boundary_distance, lattice_coords,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
R_DARK_PX = 6912
H, W, NC = 720, 960, 12
DIM = NC * H * W
_TAU_FLOOR = 1e-5          # their threshold_normal, absolute
_REL_STOP = 0.01           # their Largest/100 stop rule
_N_DIR = 150               # their CamVid N_dir
_ARM_SF = {'darkening': 1.0, 'photometric': 2.0}

_FIELDS = ['image', 'arm', 'pixel', 'clean_label', 'cbf_verdict',
           'cbl_verdict',
           'n_dirs', 'R_ell', 'tau_med', 'sigma_med_full',
           'sigma_med_lat', 'n_dirs_lat', 'R_ell_lat',
           'sigma_med_latrep', 'score_q50', 'score_q99',
           'n_floor_argmax', 'nt', 'm',
           't_fwd_s', 't_dir_s', 't_fit_s', 't_calib_s', 'error']


def adaptive_directions(Yd, rel=_REL_STOP):
    """Their stop rule on the exact deflation fixed point.

    Principal directions of Yd (centered by its own mean), kept while
    std_i > rel * std_1, plus the first triggering direction. Computed
    from the t x t Gram matrix (exact for t samples). Zero-variance
    directions (rank exhaustion) are dropped rather than kept — a
    zero direction contributes nothing to hull or decode.

    Returns (A, stds): A (N, dim) float32 row-orthonormal, stds (N,).
    """
    t = Yd.shape[0]
    Z = Yd - Yd.mean(axis=0)
    G = (Z @ Z.T).astype(np.float64)                 # (t, t)
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]
    stds = np.sqrt(evals / t)
    n_keep = len(stds)
    for i in range(1, len(stds)):
        if stds[i] <= stds[0] * rel:
            n_keep = i + 1
            break
    rank_ok = evals[:n_keep] > evals[0] * 1e-12
    n_keep = int(rank_ok.sum())
    A = np.empty((n_keep, Z.shape[1]), dtype=np.float32)
    for i in range(n_keep):
        d = Z.T @ evecs[:, i].astype(Z.dtype)
        A[i] = d / np.linalg.norm(d)
    return A, stds[:n_keep]


def run_cell(wrap, lb, ub, pix, clean_lab, rng, nt, m, n_dir,
             lp_workers=32):
    """One (image, arm) cell of the faithful pipeline.

    Runs their released protocol TWICE from the same forwards: on the
    full 8.3M-dim field (their Algorithm 1 front-end, as published)
    and on the 1,152-dim spec representation (the audited-pixel
    logits) — the protocol-pure version of the lattice-CB column.

    Returns (verdicts_fullfield, verdicts_lattice, diag).
    """
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )
    n_res = int(round(nt * 8 / 14))                  # 1200 at their Nt
    hw = H * W
    cols = np.array([[c * hw + y * W + x for c in range(NC)]
                     for (y, x) in pix])             # (P, 12)
    flat = cols.reshape(-1)

    def fwd_into(th, out):
        with torch.no_grad():
            for s in range(0, len(th), 4):
                tb = torch.as_tensor(th[s:s + 4], device='cuda')
                y = wrap(tb)
                out[s:s + 4] = y.reshape(y.shape[0], -1).cpu().numpy()

    t0 = time.time()
    th_tr = rng.uniform(lb, ub, size=(nt, len(lb))).astype(np.float32)
    Ytr = np.empty((nt, DIM), dtype=np.float32)
    fwd_into(th_tr, Ytr)
    t_fwd = time.time() - t0

    t0 = time.time()
    A, stds = adaptive_directions(Ytr[:min(n_dir, nt)])
    C = np.mean(Ytr, axis=0, dtype=np.float64).astype(np.float32)
    t_dir = time.time() - t0

    def encode(Y):
        Z = np.empty((len(Y), A.shape[0]), dtype=np.float32)
        for s in range(0, len(Y), 150):
            Z[s:s + 150] = (Y[s:s + 150] - C) @ A.T
        return Z

    t0 = time.time()
    ZH = encode(Ytr[n_res:])                         # hull vertices
    surr = BatchedClippingBlockSurrogate(batch_size=1000, verbose=False,
                                         n_workers=lp_workers)
    surr.fit(ZH)
    tau = np.zeros(DIM, dtype=np.float32)
    for s in range(0, n_res, 150):
        chunk = Ytr[s:s + 150]
        pred = surr.predict(encode(chunk)) @ A + C
        np.maximum(tau, np.abs(chunk - pred).max(axis=0), out=tau)
    np.maximum(tau, _TAU_FLOOR, out=tau)

    # same released protocol on the spec representation (audited
    # logits only) — shares the training forwards
    Ylat = Ytr[:, flat].copy()                       # (nt, 12P)
    Al, _ = adaptive_directions(Ylat[:min(n_dir, nt)])
    Cl = Ylat.mean(axis=0)
    Zl = (Ylat - Cl) @ Al.T
    surr_l = BatchedClippingBlockSurrogate(batch_size=1000,
                                           verbose=False,
                                           n_workers=lp_workers)
    surr_l.fit(Zl[n_res:])
    pred_l = surr_l.predict(Zl[:n_res]) @ Al + Cl
    tau_l = np.abs(Ylat[:n_res] - pred_l).max(axis=0)
    np.maximum(tau_l, _TAU_FLOOR, out=tau_l)
    t_fit = time.time() - t0

    t0 = time.time()
    th_ca = rng.uniform(lb, ub, size=(m, len(lb))).astype(np.float32)
    scores = np.empty(m, dtype=np.float64)
    scores_l = np.empty(m, dtype=np.float64)
    arg_tau = np.empty(m, dtype=np.float32)   # tau at score-achieving coord
    buf = np.empty((200, DIM), dtype=np.float32)
    for s in range(0, m, 200):
        b = min(200, m - s)
        fwd_into(th_ca[s:s + b], buf[:b])
        pred = surr.predict(encode(buf[:b])) @ A + C
        sc = np.abs(buf[:b] - pred) / tau
        amax = sc.argmax(axis=1)
        scores[s:s + b] = sc[np.arange(b), amax]
        arg_tau[s:s + b] = tau[amax]
        ylat = buf[:b][:, flat]
        pl = surr_l.predict((ylat - Cl) @ Al.T) @ Al + Cl
        scores_l[s:s + b] = (np.abs(ylat - pl) / tau_l).max(axis=1)
    ell = m - 1
    R_ell = float(np.sort(scores)[ell - 1])
    sigma = tau * R_ell
    R_ell_l = float(np.sort(scores_l)[ell - 1])
    sigma_l = tau_l * R_ell_l
    t_calib = time.time() - t0

    def alg2(lo_v, hi_v):
        lo = lo_v.reshape(len(pix), NC)
        hi = hi_v.reshape(len(pix), NC)
        out = []
        for p in range(len(pix)):
            lstar = int(np.argmax(lo[p]))
            if lo[p, lstar] <= np.delete(hi[p], lstar).max():
                out.append('UNKNOWN')
            elif lstar == clean_lab[p]:
                out.append('ROBUST')
            else:
                out.append('NONROBUST')
        return out

    Dv = ZH @ A[:, flat] + C[flat]                   # (900, 12P)
    verdicts = alg2(Dv.min(axis=0) - sigma[flat],
                    Dv.max(axis=0) + sigma[flat])
    Dvl = Zl[n_res:] @ Al + Cl                       # (900, 12P)
    verdicts_l = alg2(Dvl.min(axis=0) - sigma_l,
                      Dvl.max(axis=0) + sigma_l)

    n_floor = int((arg_tau <= _TAU_FLOOR * 1.001).sum())
    qs = np.quantile(scores, [0.5, 0.9, 0.99])
    diag = {'n_dirs': A.shape[0], 'R_ell': R_ell,
            'tau_med': float(np.median(tau)),
            'sigma_med_full': float(np.median(sigma)),
            'sigma_med_lat': float(np.median(sigma[flat])),
            'n_dirs_lat': Al.shape[0], 'R_ell_lat': R_ell_l,
            'sigma_med_latrep': float(np.median(sigma_l)),
            't_fwd_s': t_fwd, 't_dir_s': t_dir, 't_fit_s': t_fit,
            't_calib_s': t_calib,
            'score_q50': float(qs[0]), 'score_q90': float(qs[1]),
            'score_q99': float(qs[2]), 'n_floor_argmax': n_floor,
            'scores': scores, 'arg_tau': arg_tau,
            'scores_lat': scores_l}
    return verdicts, verdicts_l, diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', type=str, default='photometric',
                   choices=['photometric', 'darkening', 'both'])
    p.add_argument('--n-images', type=int, default=25)
    p.add_argument('--start-idx', type=int, default=0)
    p.add_argument('--end-idx', type=int, default=None,
                   help='stop before this image index (exclusive)')
    p.add_argument('--nt', type=int, default=2100)
    p.add_argument('--m', type=int, default=8000)
    p.add_argument('--n-dir', type=int, default=_N_DIR)
    p.add_argument('--lp-workers', type=int, default=32)
    p.add_argument('--out', type=str, default='cbf_main.csv')
    args = p.parse_args()
    arms = (['photometric', 'darkening'] if args.arm == 'both'
            else [args.arm])

    _OUT.mkdir(parents=True, exist_ok=True)
    net = load_bisenet().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    imgs = find_test_images(200)
    rng_sel = np.random.default_rng(_SEED)
    sel = sorted(rng_sel.choice(len(imgs), size=min(args.n_images,
                                                    len(imgs)),
                                replace=False))
    imgs = [imgs[i] for i in sel]
    lat = lattice_coords()

    out_csv = _OUT / args.out
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    if new:
        w.writeheader()
        f.flush()

    for idx, ipath in enumerate(imgs):
        if idx < args.start_idx:
            continue
        if args.end_idx is not None and idx >= args.end_idx:
            break
        x0 = load_image(ipath)
        x0_t = torch.as_tensor(x0).unsqueeze(0).cuda()
        with torch.no_grad():
            clean = net((x0_t - mean) / std_t)[0]
        clean_am = clean.argmax(0).cpu().numpy()
        bdist = boundary_distance(clean_am)
        pix = [(y, x) for (y, x) in lat if bdist[y, x] >= 4.0]
        clean_lab = [int(clean_am[y, x]) for (y, x) in pix]

        for arm in arms:
            err = ''
            try:
                wrap = CamVidNuisanceNet(net, x0, arm,
                                         r_dark=3 * R_DARK_PX
                                         ).cuda().eval()
                lb, ub = family_box(arm, _ARM_SF[arm],
                                    r_dark=3 * wrap.n_dark_px
                                    if arm == 'darkening' else 48)
                rng = np.random.default_rng(
                    [_SEED, 31, idx,
                     0 if arm == 'photometric' else 1])
                verdicts, verdicts_l, diag = run_cell(
                    wrap, lb, ub, pix, clean_lab, rng, args.nt,
                    args.m, args.n_dir, lp_workers=args.lp_workers)
                np.savez(_OUT / f'cbf_scores_{ipath.stem}_{arm}.npz',
                         scores=diag.pop('scores'),
                         arg_tau=diag.pop('arg_tau'),
                         scores_lat=diag.pop('scores_lat'))
                for j, v in enumerate(verdicts):
                    w.writerow({'image': ipath.name, 'arm': arm,
                                'pixel': j,
                                'clean_label': clean_lab[j],
                                'cbf_verdict': v,
                                'cbl_verdict': verdicts_l[j],
                                'n_dirs': diag['n_dirs'],
                                'R_ell': f"{diag['R_ell']:.5f}",
                                'tau_med': f"{diag['tau_med']:.5f}",
                                'sigma_med_full':
                                    f"{diag['sigma_med_full']:.4f}",
                                'sigma_med_lat':
                                    f"{diag['sigma_med_lat']:.4f}",
                                'n_dirs_lat': diag['n_dirs_lat'],
                                'R_ell_lat':
                                    f"{diag['R_ell_lat']:.5f}",
                                'sigma_med_latrep':
                                    f"{diag['sigma_med_latrep']:.4f}",
                                'score_q50':
                                    f"{diag['score_q50']:.3f}",
                                'score_q99':
                                    f"{diag['score_q99']:.3f}",
                                'n_floor_argmax':
                                    diag['n_floor_argmax'],
                                'nt': args.nt, 'm': args.m,
                                't_fwd_s': f"{diag['t_fwd_s']:.0f}",
                                't_dir_s': f"{diag['t_dir_s']:.0f}",
                                't_fit_s': f"{diag['t_fit_s']:.0f}",
                                't_calib_s':
                                    f"{diag['t_calib_s']:.0f}",
                                'error': ''})
                f.flush()
                n_rob = sum(v == 'ROBUST' for v in verdicts)
                n_unk = sum(v == 'UNKNOWN' for v in verdicts)
                n_rob_l = sum(v == 'ROBUST' for v in verdicts_l)
                tot = (diag['t_fwd_s'] + diag['t_dir_s']
                       + diag['t_fit_s'] + diag['t_calib_s'])
                print(f"[{idx + 1}/{len(imgs)}] {ipath.name[:18]:18s} "
                      f"{arm:12s}: CBf {n_rob}/{len(pix)} "
                      f"unk {n_unk} | CBlat {n_rob_l}/{len(pix)} "
                      f"N={diag['n_dirs']}/{diag['n_dirs_lat']} "
                      f"R={diag['R_ell']:.3f}/"
                      f"{diag['R_ell_lat']:.3f} "
                      f"sig={diag['sigma_med_lat']:.3f}/"
                      f"{diag['sigma_med_latrep']:.3f} "
                      f"({tot:.0f}s = {diag['t_fwd_s']:.0f}fwd"
                      f"+{diag['t_dir_s']:.0f}dir"
                      f"+{diag['t_fit_s']:.0f}fit"
                      f"+{diag['t_calib_s']:.0f}cal) "
                      f"scoreq50/99={diag['score_q50']:.2f}/"
                      f"{diag['score_q99']:.2f} "
                      f"floor={diag['n_floor_argmax']}/{args.m}",
                      flush=True)
                del wrap
                torch.cuda.empty_cache()
            except Exception as e:
                w.writerow({k: '' for k in _FIELDS} | {
                    'image': ipath.name, 'arm': arm, 'pixel': -1,
                    'error': f'{type(e).__name__}: {e}'})
                f.flush()
                print(f"[{idx + 1}] {ipath.name} {arm}: ERROR "
                      f"{type(e).__name__}: {e}", flush=True)
    f.close()
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
