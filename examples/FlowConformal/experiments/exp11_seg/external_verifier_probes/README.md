# External sound-verifier probe modules (NeurIPS 2026 rebuttal, Aug 3 2026)

These two files ran as ADDITIVE custom-model modules inside
alpha-beta-CROWN's `complete_verifier/custom/` directory (its
`Customized(...)` model/data interface). No source file of
alpha-beta-CROWN or NeuralSAT was modified. Copies preserved here
(Nov 2 2026) because the originals live outside this repository, at
`~/v/other/alpha-beta-CROWN/complete_verifier/custom/`.

- `bisenet_n2v_probe.py` — BiSeNet (CB paper's released ONNX) probes:
  native single-pixel head, two scale surrogates, and `bisenet_exact()`,
  the supported-operator re-expression with an in-process equivalence
  gate (argmax identical at all 691,200 pixels, max logit dev 1.5e-5).
  Behind the "equivalence-verified re-expression" OOM result.
  Paired configs/logs: `exp11_seg/outputs/abcrown_bisenet/`
  (`bisenet_{native,scale,scale2,exact}.yaml`,
  `abc_{native,scale2,exact}.log`, `nsat_*.log`).
- `resnet_photometric_probe.py` — Semantify-NN-style theta-space
  composite: exact 6-parameter photometric semantic layer + ResNet-50
  with its stem maxpool re-expressed in supported ops; two equivalence
  gates (vs torchvision ResNet-50 and vs `CompoundNuisanceNet`).
  Paired config/log: `exp9_top5/outputs/photometric_abcrown.yaml`,
  `abc_photometric.log`.

Note: paths inside both files are absolute to the original machine
(isis, user sasakis): the released `BiSeNet.onnx` under
`~/v/data/rebuttal_assets/camvid_bisenet/`, the n2v onnx2torch at
`~/v/tools/n2v/third_party/onnx2torch`, and cached inputs under this
repo's `exp11_seg/outputs/abcrown_bisenet/`. To re-run, place the
files back in `complete_verifier/custom/` and adjust those constants.
