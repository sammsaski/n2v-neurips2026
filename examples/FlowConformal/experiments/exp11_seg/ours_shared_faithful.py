"""OURS on the faithful shared front-end (banked image, photometric).

Companion to cb_faithful cell 0: replays its exact rng stream
(default_rng([47, 31, 0, 0]), th_tr then th_ca in that order), so the
adaptive directions A and center C are bit-identical to the ones whose
CB column cb_faithful.csv reports. Our method then runs at its
published operating point ON that representation:

  * flow trained on n_train = 10k fresh draws (third rng call),
    encoded to the adaptive-N space, whitened;
  * latent-norm conformal q from the SAME m = 8000 calibration draws
    CB used (eps = 1e-3, ell = 7999);
  * per-pixel callable-phi AMLS with
      phi_p(v) = margin_p(decode(v)) - slack_p,
      slack_p = tau_res[p, lab] + max_{j != lab} tau_res[p, j],
    tau_res = per-coordinate max |y - decode(encode(y))| over
    train U calib at the lattice coords (rank-m conformal box layer,
    <= 1/(m+1) extra miscoverage — total budget ~1.13e-3, the
    paper's eps+eta shape, as in pilot_shared_pca);
  * pre-registered abstention: certify only if in-ball phi >= 0.15.

Verdicts at the same 96 interior-lattice pixels; output joins the
banked main2arm rows so the four-column comparison (ours-lattice,
cb-lattice, cb-faithful-fullfield, ours-shared-faithful) is one merge.

RAM: holds (2100, 8.3M) float32 (~70 GB) transiently during the
front-end replay; freed before flow training.

Usage:
  python -m examples.FlowConformal.experiments.exp11_seg.ours_shared_faithful
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from examples.FlowConformal.experiments.exp11_seg._camvid import (
    CamVidNuisanceNet, family_box, find_test_images, load_bisenet,
    load_image,
)
from examples.FlowConformal.experiments.exp11_seg.cb_faithful import (
    adaptive_directions,
)
from examples.FlowConformal.experiments.exp11_seg.pilot import (
    boundary_distance, lattice_coords,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
NT = 2100
N_DIR = 150
M_CAL = 8000
N_FLOW = 10_000
H, W, NC = 720, 960, 12
DIM = NC * H * W
_PHI_ABSTAIN = 0.15


def main():
    from n2v.probabilistic.flow.amls_bounded import (
        amls_bounded_estimate_phi_mass,
    )
    from n2v.probabilistic.flow.calibrate import calibrate
    from n2v.probabilistic.flow.scores import FlowScore
    from n2v.probabilistic.verify_flow import _train_flow

    net = load_bisenet().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

    imgs = find_test_images(200)
    rng_sel = np.random.default_rng(_SEED)
    sel = sorted(rng_sel.choice(len(imgs), size=25, replace=False))
    ipath = imgs[sel[0]]
    assert '008970' in ipath.name, ipath.name
    print(f'image: {ipath.name} (cell 0 of cb_faithful)', flush=True)

    x0 = load_image(ipath)
    with torch.no_grad():
        clean = net((torch.as_tensor(x0).unsqueeze(0).cuda() - mean)
                    / std_t)[0]
    clean_am = clean.argmax(0).cpu().numpy()
    bdist = boundary_distance(clean_am)
    pix = [(y, x) for (y, x) in lattice_coords() if bdist[y, x] >= 4.0]
    clean_lab = [int(clean_am[y, x]) for (y, x) in pix]
    hw = H * W
    cols = np.array([[c * hw + y * W + x for c in range(NC)]
                     for (y, x) in pix])              # (P, 12)
    flat = cols.reshape(-1)

    wrap = CamVidNuisanceNet(net, x0, 'photometric').cuda().eval()
    lb, ub = family_box('photometric', 2.0)

    # exact replay of cb_faithful cell 0's stream: th_tr, th_ca, then
    # our extra flow-training draws
    rng = np.random.default_rng([_SEED, 31, 0, 0])
    th_tr = rng.uniform(lb, ub, size=(NT, len(lb))).astype(np.float32)
    th_ca = rng.uniform(lb, ub, size=(M_CAL, len(lb))).astype(np.float32)
    th_fl = rng.uniform(lb, ub, size=(N_FLOW, len(lb))).astype(np.float32)

    def fwd_into(th, out):
        with torch.no_grad():
            for s in range(0, len(th), 4):
                tb = torch.as_tensor(th[s:s + 4], device='cuda')
                y = wrap(tb)
                out[s:s + 4] = y.reshape(y.shape[0], -1).cpu().numpy()

    # ---- front-end replay ----
    t0 = time.time()
    Ytr = np.empty((NT, DIM), dtype=np.float32)
    fwd_into(th_tr, Ytr)
    A, stds = adaptive_directions(Ytr[:N_DIR])
    C = np.mean(Ytr, axis=0, dtype=np.float64).astype(np.float32)
    N = A.shape[0]
    A_lat = A[:, flat]                                # (N, 12P)
    C_lat = C[flat]
    tau_res = np.zeros(len(flat), dtype=np.float32)
    for s in range(0, NT, 150):
        chunk = Ytr[s:s + 150]
        z = (chunk - C) @ A.T
        dec_lat = z @ A_lat + C_lat
        np.maximum(tau_res, np.abs(chunk[:, flat] - dec_lat).max(axis=0),
                   out=tau_res)
    del Ytr
    print(f'front-end replay: N={N} ({time.time() - t0:.0f}s)',
          flush=True)

    # ---- calibration + flow encodes, streamed ----
    t1 = time.time()
    Zca = np.empty((M_CAL, N), dtype=np.float32)
    buf = np.empty((200, DIM), dtype=np.float32)
    for s in range(0, M_CAL, 200):
        b = min(200, M_CAL - s)
        fwd_into(th_ca[s:s + b], buf[:b])
        z = (buf[:b] - C) @ A.T
        Zca[s:s + b] = z
        dec_lat = z @ A_lat + C_lat
        np.maximum(tau_res, np.abs(buf[:b][:, flat] - dec_lat
                                   ).max(axis=0), out=tau_res)
    Zfl = np.empty((N_FLOW, N), dtype=np.float32)
    for s in range(0, N_FLOW, 200):
        b = min(200, N_FLOW - s)
        fwd_into(th_fl[s:s + b], buf[:b])
        Zfl[s:s + b] = (buf[:b] - C) @ A.T
    del buf
    print(f'encodes: calib+flow forwards ({time.time() - t1:.0f}s)',
          flush=True)

    # ---- flow + latent-norm conformal at the paper operating point ----
    t2 = time.time()
    zm = Zfl.mean(axis=0)
    zs = Zfl.std(axis=0).clip(1e-8)
    Zfl_w = torch.as_tensor((Zfl - zm) / zs, dtype=torch.float32)
    flow, _ = _train_flow(Zfl_w, N, 2000, _SEED,
                          internal_standardize=False, return_losses=True)
    flow = flow.to('cpu').eval()
    score_fn = FlowScore(flow, t=1.0, n_steps=30, method='rk4',
                         batch_size=65536)
    Zca_w = torch.as_tensor((Zca - zm) / zs, dtype=torch.float32)
    with torch.no_grad():
        q = float(calibrate(score_fn(Zca_w), M_CAL - 1))
    print(f'flow+calib: q={q:.3f} ({time.time() - t2:.0f}s)', flush=True)

    # ---- per-pixel AMLS ----
    t3 = time.time()
    A_t = torch.as_tensor(A_lat)                      # (N, 12P)
    C_t = torch.as_tensor(C_lat)
    zm_t = torch.as_tensor(zm, dtype=torch.float32)
    zs_t = torch.as_tensor(zs, dtype=torch.float32)
    tau_t = tau_res.reshape(len(pix), NC)

    def phi_p(p):
        lab = clean_lab[p]
        Ap = A_t[:, NC * p:NC * (p + 1)]
        mup = C_t[NC * p:NC * (p + 1)]
        tp = tau_t[p]
        slack = float(tp[lab] + np.delete(tp, lab).max())

        def f(v_w):
            v = v_w * zs_t.to(v_w.device) + zm_t.to(v_w.device)
            y12 = v @ Ap.to(v.device) + mup.to(v.device)
            comp = torch.cat([y12[:, :lab], y12[:, lab + 1:]], dim=1)
            return (y12[:, lab] - comp.max(dim=1).values) - slack
        return f

    kw = dict(q=q, n_samples_per_level=2_000, quantile=0.1,
              max_levels=30, n_mcmc_steps=10, mcmc_step_size=0.3,
              beta=0.001, seed=_SEED)
    verd, phis = [], []
    for p in range(len(pix)):
        r = amls_bounded_estimate_phi_mass(flow, phi_p(p), N, **kw)
        ok = (not r.detected_unsafe) and r.pi_upper <= 0.001
        thin = ok and r.final_phi < _PHI_ABSTAIN
        verd.append('ABSTAIN' if thin else 'UNSAT' if ok
                    else 'SAT_WITNESS' if r.detected_unsafe
                    else 'UNKNOWN')
        phis.append(r.final_phi)
    print(f'AMLS: {len(pix)} chains ({time.time() - t3:.0f}s)',
          flush=True)

    # ---- join with banked + faithful-CB rows ----
    main_df = pd.read_csv(_OUT / 'main2arm.csv')
    b = main_df[(main_df.image == ipath.name)
                & (main_df.arm == 'photometric')]
    b = b.set_index(b.pixel.astype(int))
    cbf_path = _OUT / 'cb_faithful.csv'
    cbf = pd.DataFrame()
    if cbf_path.exists():
        cbf = pd.read_csv(cbf_path)
        cbf = cbf[(cbf.image == ipath.name)
                  & (cbf.arm == 'photometric')]
        cbf = cbf.set_index(cbf.pixel.astype(int))
    rows = []
    for p in range(len(pix)):
        rows.append({
            'pixel': p, 'clean_label': clean_lab[p],
            'ours_shared': verd[p], 'phi': round(phis[p], 3),
            'n_dirs': N,
            'cb_faithful': cbf.loc[p, 'cbf_verdict']
            if p in getattr(cbf, 'index', []) else '',
            'ours_lattice': b.loc[p, 'ours_verdict']
            if p in b.index else '',
            'cb_lattice': b.loc[p, 'cb_verdict'] if p in b.index else '',
            'attack_sat': b.loc[p, 'attack_sat'] if p in b.index else '',
        })
    df = pd.DataFrame(rows)
    df.to_csv(_OUT / 'ours_shared_faithful.csv', index=False)
    surv = df[df.attack_sat.astype(str) == 'False']
    print(f'\n=== OURS ON FAITHFUL FRONT-END (N={N}, '
          f'attack-surviving {len(surv)}/{len(pix)}) ===')
    print(f"  ours-shared:  UNSAT {(surv.ours_shared == 'UNSAT').sum()}"
          f" | ABSTAIN {(surv.ours_shared == 'ABSTAIN').sum()} | other "
          f"{(~surv.ours_shared.isin(['UNSAT', 'ABSTAIN'])).sum()}")
    if len(cbf):
        print(f"  cb-faithful:  ROBUST "
              f"{(surv.cb_faithful == 'ROBUST').sum()} | UNKNOWN "
              f"{(surv.cb_faithful == 'UNKNOWN').sum()}")
    print(f"  [banked] ours-lattice UNSAT "
          f"{(surv.ours_lattice == 'UNSAT').sum()} | cb-lattice ROBUST "
          f"{(surv.cb_lattice == 'ROBUST').sum()}")
    print('wrote', _OUT / 'ours_shared_faithful.csv')


if __name__ == '__main__':
    main()
