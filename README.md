# Learning Reach-Set Geometry for Tighter Probabilistic Neural Network Verification — paper artifact

Archival code-and-evidence repository for the NeurIPS 2026 paper
*Learning Reach-Set Geometry for Tighter Probabilistic Neural Network
Verification* by Samuel Sasaki, Ben Wooding, and Taylor T. Johnson.
(Paper link will be added here once the camera-ready page is live.)

This repository is **self-contained**: it vendors the exact snapshot of the
`n2v` verification library the paper's numbers were produced with, together
with every experiment script, the committed result CSVs, and the evidence
artifacts behind the paper's claims. Nothing here depends on any other
repository or on the continued existence of any branch or tag elsewhere.
The `n2v` tool continues to evolve at <https://github.com/sammsaski/n2v>;
the algorithm introduced in this paper (bounded AMLS over flow-matching
reach sets with conformal calibration) lives on there in refactored form,
but **reproduction of the paper should use this snapshot only**.

## Layout

| Path | What it is |
|---|---|
| `n2v/` | the verification library, frozen at the paper state (installable: `pip install -e .`) |
| `third_party/onnx2torch/` | vendored patched onnx2torch (needed for ONNX ingestion; `pip install -e third_party/onnx2torch`) |
| `tests/` | unit tests for the library snapshot |
| `examples/FlowConformal/experiments/exp1_…exp4_, exp_ablation/` | main-paper experiments (Tables/Figures of the submission) |
| `examples/FlowConformal/experiments/exp5_resnet50/` | camera-ready: robust ResNet-50 ℓ∞ robustness (Table 1 of the camera-ready additions) |
| `examples/FlowConformal/experiments/exp9_top5/` | camera-ready: compound-nuisance top-1/top-5 certification (Tables 2–3) |
| `examples/FlowConformal/experiments/exp11_seg/` | camera-ready: CamVid/BiSeNet segmentation head-to-head + calibrated gate (Table 4) |
| `examples/FlowConformal/experiments/exp_sweep/` | camera-ready: escalated-config VNN-COMP re-runs + latent-norm vs log-density ablation |
| `examples/FlowConformal/paper/` | table/figure generators |
| `examples/ACASXu/` | ACAS Xu ONNX/vnnlib assets used by exp1/exp_sweep |
| `REPRODUCING.md` | how to reproduce everything, per experiment |

## Quick start

```bash
conda create -n n2v python=3.12 -y && conda activate n2v
pip install -e .
pip install -e third_party/onnx2torch
pip install torchvision pandas matplotlib
pytest tests/unit -x -q          # sanity: library snapshot is healthy
```

Then see [`REPRODUCING.md`](REPRODUCING.md).

## Citation

```bibtex
@inproceedings{sasaki2026reachset,
  title     = {Learning Reach-Set Geometry for Tighter Probabilistic
               Neural Network Verification},
  author    = {Sasaki, Samuel and Wooding, Ben and Johnson, Taylor T.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
}
```

## License

MIT — see [LICENSE](LICENSE). The vendored `third_party/onnx2torch`
retains its own upstream license (included in that directory).
