# Reproducing the paper's results

This file covers environment setup, external assets, and the camera-ready
experiments (Tables 1–4 of the camera-ready additions plus the discussion-phase
ablations). The main-paper experiments (Exp 1–4, verification-method ablation)
have their own complete recipe: **[examples/FlowConformal/REPRODUCING.md](examples/FlowConformal/REPRODUCING.md)** —
everything there applies unchanged, with this repository's root as `<repo root>`.

**Reproducibility classes used below**

* **Class A (pipeline results):** seeded end-to-end runs. Global seed 47.
  Conclusions and table-level numbers reproduce; individual borderline cells
  may shift by ±1–2 across GPU models/driver versions (CUDA nondeterminism in
  large-batch reductions). Committed CSVs are the as-published record.
* **Class B (sound-verifier evidence):** logs and configs of third-party
  verifier runs (α,β-CROWN, NeuralSAT). These are **hardware- and
  version-conditional facts** — e.g. an out-of-memory on a 24 GB card is a
  fact about that card. The committed logs are the evidence; re-running on
  different hardware may legitimately give different resource outcomes.
  Versions/commits of the external tools are recorded in
  `examples/FlowConformal/experiments/exp11_seg/outputs/abcrown_bisenet/meta.txt`.

---

## 1. Environment

```bash
conda create -n n2v python=3.12 -y && conda activate n2v
pip install -e .                          # the vendored n2v snapshot
pip install -e third_party/onnx2torch     # patched ONNX ingestion
pip install torchvision pandas matplotlib
pip install git+https://github.com/fra31/auto-attack.git   # APGD falsifier
pytest tests/unit -x -q
```

GPU: all camera-ready experiments ran on a single NVIDIA GPU (CUDA 12.x
driver). Per-instance wall-clock is recorded in the `wall_s` column of every
committed CSV; the full grids are multi-GPU-day workloads.

External verifiers (α,β-CROWN, NeuralSAT) are only needed for the Class-B
probes — install per examples/FlowConformal/REPRODUCING.md §1b–1c.

## 2. External assets

All experiments look for downloaded assets under `~/v/data/rebuttal_assets/`
(create it, or edit the `ASSETS`/`SAMPLE_IMAGES_DIR`/`ROBUST_CKPT` constants):

| Asset | Used by | How to get it |
|---|---|---|
| `imagenet-sample-images/` (1,000 val-style JPEGs) | exp5, exp9 | auto-cloned by `fetch_assets.py` from `EliSchwartz/imagenet-sample-images` |
| `robust_models/salman2020do_r50_linf4.pt` | exp5 robust arm | RobustBench model `Salman2020Do_R50` (ℓ∞, eps 4/255); plain torchvision state dict |
| `camvid_bisenet/BiSeNet.onnx` + CamVid test split | exp11 | released weights/data of the Clipping-Block paper (arXiv:2509.11838) |
| torchvision ResNet-50 `IMAGENET1K_V1` weights | exp5, exp9 | auto-downloaded by torchvision (see `exp5_resnet50/_assets.py` for an offline fallback) |
| VNN-COMP benchmark repos | exp_sweep, exp1 | per examples/FlowConformal/REPRODUCING.md §2 |

```bash
python -m examples.FlowConformal.experiments.exp5_resnet50.fetch_assets
# robust-variant manifest (writes outputs/exp5_manifest_robust_linf4.json):
python -c "from examples.FlowConformal.experiments.exp5_resnet50._assets \
           import build_manifest; build_manifest(variant='robust_linf4')"
```

The committed manifests/instance files pin the exact instance selections used
in the paper (selection rule: seed-47 permutation, keep correctly-classified,
take first N — stated in the paper; no cherry-picking).

---

## 3. Camera-ready Table 1 — adversarially-trained ResNet-50, full ℓ∞ balls
   (`experiments/exp5_resnet50/`)

Model: RobustBench `Salman2020Do_R50`. Instances: 50 images × eps ∈
{1,2,4,8}/255, genuine 150,528-dim boxes. No sound verifier can decide these
instances (Class-B probes below document the attempts); trust is established
by certificate parameters, the high-budget attack audit, and the
falsified-instance ledger.

```bash
cd <repo root>
# ours (bounded-AMLS union):
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_ours \
    --model-variant robust_linf4 --eps 1,2,4,8 --n-images 50 \
    --output-csv examples/FlowConformal/experiments/exp5_resnet50/outputs/exp5_resnet50robust_imagenet_ours.csv
# Clipping-Block(+PCA-32) baseline at the same operating point, m=8000:
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_hashemi_clipping_pca \
    --model-variant robust_linf4 --eps 1,2,4,8 --n-images 50 --m 8000 \
    --output-csv .../exp5_resnet50robust_imagenet_hashemi_clipping_pca_m8000.csv
# high-budget APGD audit of every certified-UNSAT instance (10x100):
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_apgd_audit \
    --model-variant robust_linf4 --eps 1,2,4,8
# certifier-only verdicts on the falsified instances (false-UNSAT ledger):
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_certifiers_on_falsified --lane ours
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_run_certifiers_on_falsified --lane cb
# table:
python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_make_table \
    --ours-csv .../exp5_resnet50robust_imagenet_ours.csv \
    --cb-csv   .../exp5_resnet50robust_imagenet_hashemi_clipping_pca_m8000.csv
```

Expected: `exp5_make_table` run against the committed CSVs prints exactly the
paper's Table 1. Counterexample receipts for every falsified instance are
committed under `outputs/cex/` (see §7).

## 4. Camera-ready Tables 2–3 — compound-nuisance top-1/top-5 certification
   (`experiments/exp9_top5/`)

Vanilla torchvision ResNet-50; 6-parameter photometric + geometric nuisance
box (`R5S2T2`), 50 images pinned by the committed
`compound_instances.json` (+`_add29`/`_add30`).

```bash
# both arms (ours + CB) + in-row top-5 audit; writes compound_headline.csv:
python -m examples.FlowConformal.experiments.exp9_top5.compound_run \
    --n-images 50 --out compound_headline.csv
# top-1 attack lane + top-1 audit (50k draws/cert, PGD 10x100):
python -m examples.FlowConformal.experiments.exp9_top5.top1_attack_lane \
    --source compound_headline.csv --out compound_top1_attack_r50.csv
# CB-faithfulness validation lane (12-image head-to-head, test mode; reads
# the committed stageA_results.csv + top5_instances.json):
python -m examples.FlowConformal.experiments.exp9_top5.cb_paper_lane
```

Expected (committed CSVs; tallies match the paper): among 50 images —
top-1: ours certifies 28 (1 of which the attack lane falsifies → 27 standing)
vs CB 16; top-5: ours 43 (−1 → 42) vs CB 32. Audit across all 71 certificates
(50,000 draws each, 3,550,000 total): 68 with zero violations, 2 below the
certified bound (2.0e-5, 4.0e-4), 1 exceeding it (1.40e-3, binomial lo95
1.09e-3, instance `n02096437_Dandie_Dinmont.JPEG`) — reported as measured.

## 5. Camera-ready Table 4 — CamVid/BiSeNet head-to-head + calibrated gate
   (`experiments/exp11_seg/`)

25 CamVid test images × {darkening (their adversary), photometric (gap arm)};
per-pixel verdicts on a 96-point interior lattice.

```bash
# ours + protocol-CB, both arms:
python -m examples.FlowConformal.experiments.exp11_seg.main_run --n-images 25
# CB-as-released (faithful reimplementation, their exact operating point),
# both arms, run in two halves as committed (g0 = images 0-12, g1 = 13-24):
python -m examples.FlowConformal.experiments.exp11_seg.cb_faithful \
    --arm both --start-idx 0  --end-idx 13 --out cbf_main_g0.csv
python -m examples.FlowConformal.experiments.exp11_seg.cb_faithful \
    --arm both --start-idx 13 --out cbf_main_g1.csv
# bit-reproducibility receipt (photometric cell 0 re-run; must match g0's
# first image exactly):
python -m examples.FlowConformal.experiments.exp11_seg.cb_faithful \
    --arm photometric --end-idx 1 --out cbf_cell0_rerun.csv
# calibrated gate (12 held-out images) + 2x2 attribution (reads the
# committed main2arm.csv and cb_faithful.csv):
python -m examples.FlowConformal.experiments.exp11_seg.cal_gate --n-images 12
python -m examples.FlowConformal.experiments.exp11_seg.ours_shared_faithful
```

Per-cell score receipts (R_ℓ/σ mechanism) are committed as
`outputs/cbf_scores_*.npz`.

## 6. Discussion-phase ablations (`experiments/exp_sweep/`)

```bash
# escalated-config re-runs of the Exp-1 UNKNOWN instances
# (source of the ACAS Xu property-split numbers in the discussion):
python -m examples.FlowConformal.experiments.exp_sweep.sweep_unknowns \
    --benchmark acasxu_2023
# latent-norm vs log-density scoring ablation (3 seeds x 4 benchmarks):
python -m examples.FlowConformal.experiments.exp_sweep.sweep_logdensity_vs_naive
```

## 7. Counterexample receipts (`exp5_resnet50/outputs/cex/*.npz`)

Every `falsified`/false-UNSAT claim is backed by a committed counterexample:
the perturbed input found by the attack, validated before being recorded.
Each receipt is self-verifying — load it, check ‖x_adv − x0‖∞ ≤ eps (ball
membership) and that one forward pass changes the arg-max — independent of
this codebase. Prefixes: bare name = ours lane, `cb__` = Clipping-Block lane,
`audit__` = high-budget audit flips.

## 8. Class-B evidence: why no sound-verifier column exists

The paper states that no sound verifier could decide the camera-ready
instances. The committed evidence:

* `experiments/exp5_resnet50/outputs/abc_*.log`, `nsat_*.log` — α,β-CROWN and
  NeuralSAT attempts on the ResNet-50 instances (probe ladder: tiny/single/full).
* `experiments/exp9_top5/outputs/photometric_abcrown.yaml`,
  `photometric_top1.vnnlib`, `abc_photometric.log`, `nsat_photometric.log` —
  the exact semantic-layer encoding of the photometric subfamily
  (Semantify-NN-style; the sound frontier for the full compound family is
  1–2 transform parameters on MNIST/CIFAR-scale networks).
* `experiments/exp11_seg/outputs/abcrown_bisenet/` — four α,β-CROWN configs
  (native/scale/scale2/exact) on BiSeNet, all 11 logs, `meta.txt`
  (tool versions/commits), `x0.npy` (cached input).
* `experiments/exp11_seg/external_verifier_probes/` — the probe constructions
  (BiSeNet single-pixel head via patched onnx2torch; exact photometric
  composite). Running them regenerates the large verifier encodings
  (`*.onnx`, `*.vnnlib`) that are deliberately not committed (up to 206 MB;
  regenerable; `.gitignore`d).

These logs document outcomes on the campaign hardware (incl. GPU-memory
exhaustion on a 24 GB card); on other hardware the resource outcomes may
differ — the claim they support is "no decision was obtained", not a timing.

## 9. Figures and tables

Main-paper generators: examples/FlowConformal/REPRODUCING.md §5.
Camera-ready tables: `exp5_make_table.py` (§3 above); Tables 2–4 tally
directly from the committed CSVs named above.
