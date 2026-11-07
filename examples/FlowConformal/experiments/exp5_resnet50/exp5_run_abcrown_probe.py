"""Exp 5 — documented alpha-beta-CROWN attempt on ResNet-50 instances.

Converts N (default 2) exp5 instances to VNN-COMP format (ONNX export
of the pixel-space wrapper + vnnlib with all 150,528 input bounds and
the 999-disjunct argmax property) and runs the VNN-COMP winner's own
pipeline on them, with its vnncomp22 vggnet16 config (its config for
224x224x3 / 1000-class networks).

Purpose: convert the claim "no sound verifier can run ResNet-50 at
full-dimensional eps balls" from an assertion into a measured, citable
failure mode (OOM / timeout / unknown). Any outcome is the data point;
an export failure is itself reportable. Timeboxed and non-gating.

Usage::

    cd <repo root>
    python -m \
      examples.FlowConformal.experiments.exp5_resnet50.exp5_run_abcrown_probe \
      [--indices 0 3] [--timeout 3600]
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import time
from pathlib import Path

import numpy as np
import torch

from examples.FlowConformal.experiments._external_verifiers import (
    ABCROWN_REPO,
    run_alpha_beta_crown,
)
from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    load_network,
)
from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    DEFAULT_EPS_LIST,
    list_instances,
)

_OUT_DIR = Path(__file__).resolve().parent / 'outputs'
_VNN_DIR = _OUT_DIR / 'abcrown_probe'
_CONFIG = (ABCROWN_REPO / 'complete_verifier' / 'exp_configs'
           / 'vnncomp22' / 'vggnet16.yaml')

_FIELDS = ['instance', 'eps', 'timeout_s', 'verdict', 'wall_s',
           'error', 'timestamp']


def _export_onnx(path: Path) -> None:
    """Export the pixel-space wrapper: input (1, 150528) -> (1, 1000)."""
    net = load_network().cpu().eval()
    dummy = torch.zeros(1, 150528)
    torch.onnx.export(
        net, dummy, str(path),
        input_names=['X'], output_names=['Y'],
        opset_version=17, do_constant_folding=True,
        # dynamic batch: alpha-beta-CROWN batches the spec disjuncts
        # through the network; a baked batch-1 Reshape breaks it.
        dynamic_axes={'X': {0: 'batch'}, 'Y': {0: 'batch'}})


def _write_vnnlib(path: Path, lb: np.ndarray, ub: np.ndarray,
                  true_class: int, n_classes: int = 1000) -> None:
    with open(path, 'w') as f:
        f.write('; exp5 resnet50 argmax-preservation property\n')
        for i in range(lb.size):
            f.write(f'(declare-const X_{i} Real)\n')
        for j in range(n_classes):
            f.write(f'(declare-const Y_{j} Real)\n')
        for i in range(lb.size):
            f.write(f'(assert (>= X_{i} {lb[i]:.8f}))\n')
            f.write(f'(assert (<= X_{i} {ub[i]:.8f}))\n')
        f.write('(assert (or\n')
        for j in range(n_classes):
            if j == true_class:
                continue
            f.write(f'  (and (>= Y_{j} Y_{true_class}))\n')
        f.write('))\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--indices', type=int, nargs='+', default=[0, 3],
                   help='instance indices into the (image-major x eps) '
                        'grid; default [0, 3] = image 0 at smallest and '
                        'largest default eps')
    p.add_argument('--n-images', type=int, default=50)
    p.add_argument('--eps', type=str, default='0.5,1,2,4')
    p.add_argument('--timeout', type=int, default=3600)
    args = p.parse_args()

    eps_list = tuple(float(t) / 255.0 for t in args.eps.split(','))
    instances = list_instances(n_images=args.n_images, eps_list=eps_list)

    _VNN_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = _VNN_DIR / 'resnet50_pixelspace.onnx'
    if not onnx_path.exists():
        print(f'[probe] exporting ONNX -> {onnx_path}', flush=True)
        _export_onnx(onnx_path)
        print(f'[probe] ONNX size: '
              f'{onnx_path.stat().st_size / 1e6:.0f} MB', flush=True)

    out_csv = _OUT_DIR / 'exp5_resnet50_imagenet_abcrown_probe.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        for idx in args.indices:
            name, loader, _t = instances[idx]
            img_file, tag = name.split('+eps')
            print(f'[probe] instance {idx}: {name} '
                  f'(timeout {args.timeout}s)', flush=True)
            row = {_f: '' for _f in _FIELDS}
            row.update({
                'instance': name, 'eps': tag, 'timeout_s': args.timeout,
                'timestamp': _dt.datetime.now(
                    tz=_dt.timezone.utc).isoformat(),
            })
            t0 = time.time()
            try:
                network, boxes, spec, _ = loader()
                lb, ub = boxes[0]
                true_class = int(np.nonzero(
                    np.asarray(spec[0]['Hg'][0].G)[0] == 1.0)[0][0])
                vnn_path = _VNN_DIR / f'{name.replace("+", "__")}.vnnlib'
                if not vnn_path.exists():
                    _write_vnnlib(vnn_path, np.asarray(lb).flatten(),
                                  np.asarray(ub).flatten(), true_class)
                verdict, wall, err = run_alpha_beta_crown(
                    onnx_path, vnn_path, args.timeout,
                    config_yaml=_CONFIG,
                    instance_tag=f'exp5_{idx}',
                    # skip the PGD pre-attack: this host's NVML
                    # driver mismatch hard-asserts in the attack
                    # module's allocator path; bound propagation is
                    # the stage the probe characterizes anyway.
                    extra_args=['--pgd_order', 'skip'])
                row.update({
                    'verdict': verdict,
                    'wall_s': f'{wall:.1f}' if wall is not None
                              else f'{time.time() - t0:.1f}',
                    'error': err or '',
                })
            except Exception as e:
                row.update({'verdict': 'HARNESS_ERROR',
                            'wall_s': f'{time.time() - t0:.1f}',
                            'error': f'{type(e).__name__}: {e}'})
            writer.writerow(row)
            f.flush()
            print(f'[probe]   -> {row["verdict"]} '
                  f'({row["wall_s"]}s) {row["error"][:200]}', flush=True)

    print(f'[probe] wrote {out_csv}')


if __name__ == '__main__':
    main()
