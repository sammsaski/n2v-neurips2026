# Exp 5 — ResNet-50 / ImageNet local robustness (NeurIPS 2026 rebuttal)

Rebuttal experiment answering Reviewer 3's condition ("stronger results
that set them apart from the deterministic verifier and Clipping-Block,
ideally on ResNet-50"). Verifies local robustness of torchvision
ResNet-50 (IMAGENET1K_V1, 25M params) around correctly-classified
public sample images, with **genuine full-dimensional l-inf balls**
(all 150,528 input dims perturbed) — in contrast to VNN-COMP's
`vggnet16_2022`, whose specs perturb a single pixel (width 2e-4) and
are solved 19/19 by alpha-beta-CROWN.

## Instances

- Nominal inputs: `EliSchwartz/imagenet-sample-images` (1,000 public
  val-style JPEGs, one per class), preprocessed with the IMAGENET1K_V1
  eval geometry (resize 256 → center crop 224), pixels in [0, 1].
- Selection rule (no cherry-picking): seed-47 permutation of the 1,000
  images, keep those the model classifies correctly (890/1000), take
  the first `--n-images` (default 50). Manifest:
  `outputs/exp5_manifest.json` (built by `fetch_assets.py`).
- Instance = (image, eps): input box `clip(x0 ± eps, 0, 1)`,
  eps ∈ {0.5, 1, 2, 4}/255 by default (`--eps`).
- Spec: argmax preservation — unsafe region U = ∪_{j≠c} {y_j ≥ y_c},
  encoded as one AND-of-OR group with 999 disjuncts (same format and
  sign convention as tinyimagenet_2024), verified with single-chain
  union bounded AMLS (`amls_bounded_union`).

## Honesty protocol (stated in the rebuttal)

No sound verifier can decide these instances; **no ground-truth column
exists at this scale — that is the point of the regime.** Trust is
established by:

1. SAT verdicts are concrete counterexamples validated on the real
   network (sound by construction; stored under `outputs/cex/`).
2. UNSAT verdicts carry the per-instance joint certificate
   (Pr[f(x) ∈ U] ≤ ε + ε₂_upper at confidence δ₁·(1−β) ≈ 0.996) and
   are stress-tested by a high-budget APGD audit
   (`exp5_run_apgd_audit.py`, 10 restarts × 100 steps). Audit flips
   are reported, not suppressed (a found counterexample with W-mass
   below the certified bound is the icicle geometry of §4.2, not a
   contradiction).
3. Cross-method agreement with Clipping-Block(+PCA) on identical
   instances at the identical conformal operating point.

## Runners

| Script | Purpose |
|---|---|
| `fetch_assets.py` | Clone sample images, check weights, build manifest |
| `exp5_run_ours.py` | Flow + conformal + bounded-AMLS-union pipeline |
| `exp5_run_hashemi_clipping_pca.py` | Clipping-Block(+PCA-32) baseline, same instances |
| `exp5_run_apgd_audit.py` | High-budget APGD audit of UNSAT decisions |
| `exp5_run_abcrown_probe.py` | Documented alpha-beta-CROWN attempt (2 instances) |

All runners follow the exp2 conventions: `--instance-idx`,
`--list-instances`, `--start-idx` (resume), append-per-row CSV,
`--output-csv` for non-default outputs. Requires the
`forward_batch_size` chunked-forward patch in
`n2v/probabilistic/verify_flow.py` (tested by
`tests/unit/probabilistic/flow/test_forward_chunking.py`).
