"""Segmentation pilot — decides the four-arm design before any
certification run (Sam gate: report, do NOT launch the main run).

Measures, per (image, family[, scale]):
  sigma_med      CB's per-coordinate inflation on the lattice rep
                 (PCA-32 + hull + conformal, the REAL instrument)
  CB verdicts    per-lattice-pixel Algorithm-2 robust/unknown/nonrobust
  ours_q001      per-pixel winner-margin 0.1% quantile (plausibility)
  sampleSAT      pixels whose margin goes <= 0 in the sample cloud
  dark_maxdelta  arm-1 registration: max |logit change| on the lattice
  flip fractions (geophoto only) pixels changing argmax, fixed-frame
                 vs canonical-frame (warp-back) — validates the arm-2
                 metric fix

Lattice: 8x12 interior grid (96 pixels x 12 classes = 1152 dims),
boundary distance recorded per pixel from the clean argmax map.

Usage:
  python -m examples.FlowConformal.experiments.exp11_seg.pilot
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments.exp11_seg._camvid import (
    H, W, CamVidNuisanceNet, family_box, find_test_images, load_bisenet,
    load_image, warp_back,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
N_SAMPLES = 1200
N_WARP_CHECK = 64
R_DARK_PX = 6912          # their 1% operating point

_LAT_R = np.linspace(0.15, 0.85, 8)
_LAT_C = np.linspace(0.10, 0.90, 12)

_CELLS = [('darkening', 1.0), ('photometric', 1.0), ('photometric', 2.0),
          ('blur', 1.0), ('blur', 2.0), ('geophoto', 1.0)]

_FIELDS = ['image', 'family', 'sf', 'sigma_med', 'cb_robust', 'cb_unknown',
           'cb_nonrobust', 'ours_q001_med', 'ours_q001_min',
           'ours_plausible', 'sampleSAT_px', 'dark_maxdelta',
           'flip_fixed_pct', 'flip_canon_pct', 'wall_s']


def lattice_coords():
    ys = (np.array(_LAT_R) * H).astype(int)
    xs = (np.array(_LAT_C) * W).astype(int)
    return [(y, x) for y in ys for x in xs]


def boundary_distance(clean_argmax):
    """Per-pixel distance to nearest class boundary (clean argmax map)."""
    from scipy.ndimage import distance_transform_edt
    am = clean_argmax
    edges = np.zeros_like(am, dtype=bool)
    edges[:-1, :] |= am[:-1, :] != am[1:, :]
    edges[:, :-1] |= am[:, :-1] != am[:, 1:]
    return distance_transform_edt(~edges)


def cb_lane(Y, clean_lab, pix_cols):
    """Real-instrument CB on the lattice rep: PCA-32 + hull +
    conformal sigma, then per-pixel Algorithm-2 verdicts."""
    from n2v.probabilistic.conformal import conformal_inference
    from n2v.probabilistic.dimensionality.deflation_pca import DeflationPCA
    from n2v.probabilistic.surrogates.clipping_block import (
        BatchedClippingBlockSurrogate,
    )
    Y = np.asarray(Y, dtype=np.float64)
    n = len(Y)
    Y_tr, Y_ca = Y[:n // 2], Y[n // 2:]
    pca = DeflationPCA(n_components=32, verbose=False)
    Z_tr = pca.fit_transform(Y_tr)
    surr = BatchedClippingBlockSurrogate(batch_size=1000, verbose=False,
                                         n_workers=16)
    surr.fit(Z_tr)
    P_ca = pca.inverse_transform(surr.predict(pca.transform(Y_ca)))
    P_tr = pca.inverse_transform(surr.predict(Z_tr))
    g = conformal_inference(training_errors=Y_tr - P_tr,
                            calibration_errors=Y_ca - P_ca,
                            m=len(Y_ca), ell=len(Y_ca) - 1, epsilon=0.001)
    sigma = np.asarray(g.inflation).flatten()
    D = pca.inverse_transform(Z_tr)                     # hull verts decoded
    lo = D.min(axis=0) - sigma
    hi = D.max(axis=0) + sigma
    rob = unk = non = 0
    for p, cols in enumerate(pix_cols):
        l_lo, l_hi = lo[cols], hi[cols]
        lstar = int(np.argmax(l_lo))
        others = np.delete(l_hi, lstar)
        if l_lo[lstar] <= others.max():
            unk += 1
        elif lstar == clean_lab[p]:
            rob += 1
        else:
            non += 1
    return float(np.median(sigma)), rob, unk, non


def main(n_images=6):
    _OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(_SEED)
    net = load_bisenet().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    imgs_all = find_test_images(200)
    _r = np.random.default_rng(_SEED)
    _s = sorted(_r.choice(len(imgs_all), size=min(n_images, len(imgs_all)), replace=False))
    imgs = [imgs_all[i] for i in _s]
    lat = lattice_coords()
    rng = np.random.default_rng(_SEED)

    f = open(_OUT / ('pilot_n' + str(n_images) + '.csv'), 'w', newline='')
    w = csv.DictWriter(f, fieldnames=_FIELDS)
    w.writeheader()

    for ipath in imgs:
        x0 = load_image(ipath)
        x0_t = torch.as_tensor(x0).unsqueeze(0).cuda()
        with torch.no_grad():
            clean = net((x0_t - mean) / std)[0]          # (12, H, W)
        clean_am = clean.argmax(0).cpu().numpy()
        bdist = boundary_distance(clean_am)
        # keep lattice pixels >= 4 px from a clean boundary (trimap)
        pix = [(y, x) for (y, x) in lat if bdist[y, x] >= 4.0]
        clean_lab = [int(clean_am[y, x]) for (y, x) in pix]
        pix_cols = [list(range(12 * i, 12 * (i + 1)))
                    for i in range(len(pix))]

        for family, sf in _CELLS:
            t0 = time.time()
            wrap = CamVidNuisanceNet(net, x0, family,
                                     r_dark=3 * R_DARK_PX).cuda().eval()
            lb, ub = family_box(family, sf, r_dark=3 * wrap.n_dark_px
                                if family == 'darkening' else 48)
            th = rng.uniform(lb, ub, size=(N_SAMPLES, len(lb))
                             ).astype(np.float32)
            Y = np.empty((N_SAMPLES, 12 * len(pix)), dtype=np.float32)
            margins = np.empty((N_SAMPLES, len(pix)), dtype=np.float32)
            B = 8
            with torch.no_grad():
                for s in range(0, N_SAMPLES, B):
                    tb = torch.as_tensor(th[s:s + B], device='cuda')
                    out = wrap(tb)                        # (b,12,H,W)
                    for j, (y, x) in enumerate(pix):
                        v = out[:, :, y, x]               # (b,12)
                        Y[s:s + B, 12 * j:12 * (j + 1)] = v.cpu().numpy()
                        lab = clean_lab[j]
                        m = v[:, lab] - torch.cat(
                            [v[:, :lab], v[:, lab + 1:]], 1).max(1).values
                        margins[s:s + B, j] = m.cpu().numpy()

            sig, rob, unk, non = cb_lane(Y, clean_lab, pix_cols)
            q001 = np.quantile(margins, 0.001, axis=0)
            samp_sat = int((margins.min(axis=0) <= 0).sum())
            plausible = int((q001 > 0.5).sum())

            dark_delta = ''
            if family == 'darkening':
                cl = np.array([clean[ :, y, x].cpu().numpy()
                               for (y, x) in pix]).reshape(1, -1)
                dark_delta = f'{np.abs(Y - cl).max():.4f}'

            flip_f = flip_c = ''
            if family == 'geophoto':
                nf = nc = 0
                tot = 0
                with torch.no_grad():
                    for s in range(0, N_WARP_CHECK, 4):
                        tb = torch.as_tensor(th[s:s + 4], device='cuda')
                        out = wrap(tb)
                        am = out.argmax(1)
                        nf += int((am != torch.as_tensor(
                            clean_am, device='cuda')).sum())
                        wb, mask = warp_back(out, wrap.geo_params(tb))
                        amw = wb.argmax(1)
                        ok = mask[:, 0]
                        nc += int(((amw != torch.as_tensor(
                            clean_am, device='cuda')) & ok).sum())
                        tot += int(ok.sum())
                flip_f = f'{100 * nf / (N_WARP_CHECK // 4 * 4 * H * W):.2f}'
                flip_c = f'{100 * nc / max(tot, 1):.2f}'

            row = {'image': ipath.name, 'family': family, 'sf': sf,
                   'sigma_med': f'{sig:.4f}', 'cb_robust': rob,
                   'cb_unknown': unk, 'cb_nonrobust': non,
                   'ours_q001_med': f'{np.median(q001):.3f}',
                   'ours_q001_min': f'{q001.min():.3f}',
                   'ours_plausible': plausible,
                   'sampleSAT_px': samp_sat,
                   'dark_maxdelta': dark_delta,
                   'flip_fixed_pct': flip_f, 'flip_canon_pct': flip_c,
                   'wall_s': f'{time.time() - t0:.1f}'}
            w.writerow(row)
            f.flush()
            print(f"{ipath.name[:18]:18s} {family:12s} sf={sf}: "
                  f"sig={sig:5.2f} CB r/u/n={rob}/{unk}/{non} "
                  f"q001med={np.median(q001):6.2f} SATpx={samp_sat} "
                  f"dark_d={dark_delta or '-':>7s} "
                  f"flips f/c={flip_f or '-'}/{flip_c or '-'} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            del wrap
            torch.cuda.empty_cache()
    f.close()
    print('wrote', _OUT / ('pilot_n' + str(n_images) + '.csv'))


if __name__ == '__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
