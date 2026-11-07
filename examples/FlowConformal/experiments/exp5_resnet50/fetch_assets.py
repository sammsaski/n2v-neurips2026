"""Exp 5 — one-shot asset fetch + manifest build.

Usage::

    cd <repo root>
    python -m examples.FlowConformal.experiments.exp5_resnet50.fetch_assets
        [--force-manifest]

Idempotent: clones the sample-image repo if missing, checks the
ResNet-50 weights load, and (re)builds the instance-selection manifest.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    MANIFEST_PATH,
    SAMPLE_IMAGES_DIR,
    build_manifest,
    load_network,
)

_REPO_URL = 'https://github.com/EliSchwartz/imagenet-sample-images.git'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--force-manifest', action='store_true')
    args = p.parse_args()

    if not SAMPLE_IMAGES_DIR.exists():
        SAMPLE_IMAGES_DIR.parent.mkdir(parents=True, exist_ok=True)
        print(f'[exp5] cloning {_REPO_URL} -> {SAMPLE_IMAGES_DIR}')
        subprocess.run(
            ['git', 'clone', '--depth', '1', _REPO_URL,
             str(SAMPLE_IMAGES_DIR)],
            check=True)
    n_imgs = len(list(SAMPLE_IMAGES_DIR.glob('*.JPEG')))
    print(f'[exp5] sample images: {n_imgs} at {SAMPLE_IMAGES_DIR}')

    try:
        load_network()
        print('[exp5] resnet50 IMAGENET1K_V1 weights: OK')
    except Exception as e:
        print(f'[exp5] weight load failed ({type(e).__name__}: {e}).\n'
              f'If SSL-related, fetch with system curl:\n'
              f'  curl -sL -o ~/.cache/torch/hub/checkpoints/'
              f'resnet50-0676ba61.pth '
              f'https://download.pytorch.org/models/resnet50-0676ba61.pth',
              file=sys.stderr)
        sys.exit(1)

    if MANIFEST_PATH.exists() and not args.force_manifest:
        print(f'[exp5] manifest exists: {MANIFEST_PATH} (use '
              f'--force-manifest to rebuild)')
    else:
        build_manifest()


if __name__ == '__main__':
    main()
