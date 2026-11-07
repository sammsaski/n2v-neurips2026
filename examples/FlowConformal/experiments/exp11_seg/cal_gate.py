"""Risk-controlled abstention gate: calibration on FRESH CamVid images.

Runs our lane + the evaluation-budget attack on 12 CamVid test images
that are provably disjoint from the 25 evaluation images (seeded
selection from the remaining pool). Output: per-pixel (phi,
attack_sat) pairs -> outputs/cal_gate.csv.

Downstream analysis (in-CSV, done by the caller): Learn-then-Test
fixed-sequence selection over the gate grid t in {6,4,3,2,1.5,1,0.5,
0.15} from safest to loosest — for each t, the Clopper-Pearson 95%
upper bound on P[attack-SAT | raw cert, phi >= t]; the selected gate
for target alpha* is the loosest t whose every-safer-t bound also
passed. Applied frozen to the banked 25-image evaluation.

Photometric arm only (the reported arm). Same operating point and
attack budget as main_run: ours n_train=10k, m=8000, grouped-then-
individual AMLS; attack = 20k draws + PGD 6x60.

Usage:
  python -m examples.FlowConformal.experiments.exp11_seg.cal_gate \
      [--n-images 12]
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
from examples.FlowConformal.experiments.exp11_seg.main_run import (
    LatticeHead, ours_lane,
)
from examples.FlowConformal.experiments.exp11_seg.pilot import (
    boundary_distance, lattice_coords,
)

_OUT = Path(__file__).resolve().parent / 'outputs'
_SEED = 47
_N_ATTACK = 20_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=12)
    args = p.parse_args()

    net = load_bisenet().cuda()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    imgs = find_test_images(200)
    rng_sel = np.random.default_rng(_SEED)
    eval_sel = set(rng_sel.choice(len(imgs), size=25, replace=False))
    pool = [i for i in range(len(imgs)) if i not in eval_sel]
    rng_cal = np.random.default_rng([_SEED, 555])
    cal = sorted(rng_cal.choice(pool, size=args.n_images, replace=False))
    assert not (set(cal) & eval_sel)
    print(f'calibration images (disjoint from eval 25): '
          f'{[imgs[i].name for i in cal]}', flush=True)

    out_csv = _OUT / 'cal_gate.csv'
    new = not out_csv.exists()
    f = open(out_csv, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=['image', 'pixel', 'clean_label',
                                      'verdict', 'phi', 'attack_sat',
                                      'q', 'coverage'])
    if new:
        w.writeheader()
        f.flush()

    rng = np.random.default_rng([_SEED, 556])
    for k, i in enumerate(cal):
        ipath = imgs[i]
        t0 = time.time()
        x0 = load_image(ipath)
        with torch.no_grad():
            clean = net((torch.as_tensor(x0).unsqueeze(0).cuda() - mean)
                        / std_t)[0]
        clean_am = clean.argmax(0).cpu().numpy()
        bdist = boundary_distance(clean_am)
        pix = [(y, x) for (y, x) in lattice_coords()
               if bdist[y, x] >= 4.0]
        clean_lab = [int(clean_am[y, x]) for (y, x) in pix]

        wrap = CamVidNuisanceNet(net, x0, 'photometric').cuda().eval()
        lb, ub = family_box('photometric', 2.0)
        head = LatticeHead(wrap, pix).cuda().eval()

        ours_v, phis, calib = ours_lane(head, lb, ub, clean_lab,
                                        len(pix))

        # attack, evaluation budget: 20k draws + PGD 6x60
        th_au = rng.uniform(lb, ub, size=(_N_ATTACK, len(lb))
                            ).astype(np.float32)
        mins = np.full(len(pix), np.inf)
        lab_t = torch.tensor(clean_lab, device='cuda')

        def margins(Y):
            Y = Y.view(-1, len(pix), 12)
            vlab = Y.gather(2, lab_t.view(1, -1, 1).expand(
                Y.shape[0], -1, 1))[:, :, 0]
            Ym = Y.clone()
            Ym.scatter_(2, lab_t.view(1, -1, 1).expand(
                Y.shape[0], -1, 1), -1e9)
            return vlab - Ym.max(dim=2).values

        with torch.no_grad():
            for s in range(0, _N_ATTACK, 8):
                tb = torch.as_tensor(th_au[s:s + 8], device='cuda')
                m = margins(head(tb)).cpu().numpy()
                mins = np.minimum(mins, m.min(axis=0))
        lb_t = torch.as_tensor(lb, dtype=torch.float32, device='cuda')
        ub_t = torch.as_tensor(ub, dtype=torch.float32, device='cuda')
        lr = (ub_t - lb_t) / 8.0
        for rs in range(6):
            g = torch.Generator(device='cuda').manual_seed(_SEED + rs)
            th = lb_t + (ub_t - lb_t) * torch.rand(
                (4, len(lb)), generator=g, device='cuda')
            th = th.detach().requires_grad_(True)
            for _ in range(60):
                mm = margins(head(th.clamp(lb_t, ub_t))).min()
                gr = torch.autograd.grad(mm, th)[0]
                with torch.no_grad():
                    th -= lr * gr.sign()
                    th.clamp_(lb_t, ub_t)
            with torch.no_grad():
                m = margins(head(th)).min(dim=0).values.cpu().numpy()
                mins = np.minimum(mins, m)

        for j in range(len(pix)):
            w.writerow({'image': ipath.name, 'pixel': j,
                        'clean_label': clean_lab[j],
                        'verdict': ours_v[j],
                        'phi': f'{phis[j]:.4f}'
                        if phis[j] is not None else '',
                        'attack_sat': str(mins[j] <= 0),
                        'q': f"{calib['q']:.4f}",
                        'coverage':
                            f"{calib['coverage_empirical']:.4f}"})
        f.flush()
        nu = sum(v == 'UNSAT' for v in ours_v)
        na = int((mins <= 0).sum())
        print(f'[{k + 1}/{len(cal)}] {ipath.name[:20]:20s} '
              f'certs {nu}/{len(pix)} attackSAT {na} '
              f'({time.time() - t0:.0f}s)', flush=True)
        del wrap, head
        torch.cuda.empty_cache()
    f.close()
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
