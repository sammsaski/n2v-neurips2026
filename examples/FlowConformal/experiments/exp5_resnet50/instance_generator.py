"""Exp 5 — instance list: (image, eps) grid over ResNet-50.

Each instance is one (nominal image, l-inf radius) pair:

  * input box  = clip(x0 - eps, 0, 1) .. clip(x0 + eps, 0, 1), all
    150,528 pixel dims perturbed (genuine full-dimensional ball — in
    contrast to e.g. VNN-COMP's vggnet16_2022, which perturbs a single
    pixel and is solved 19/19 by alpha-beta-CROWN);
  * spec = argmax preservation for the true class c, i.e. unsafe
    region U = union over j != c of { y : y_j >= y_c }, encoded in the
    repo's AND-of-OR group format (single group, 999 disjuncts) with
    the same sign convention as the VNN-COMP classification
    benchmarks: HalfSpace row +1 at c, -1 at j, offset 0, so unsafe
    iff y_c - y_j <= 0. Verified against the tinyimagenet_2024 vnnlib
    parse (K=199 disjuncts, identical structure).

Default eps grid: {0.5, 1, 2, 4}/255.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    INPUT_DIM,
    load_network,
    preprocess_image,
    selected_images,
    SAMPLE_IMAGES_DIR,
)
from n2v.sets.halfspace import HalfSpace

N_CLASSES = 1000
DEFAULT_EPS_LIST: Tuple[float, ...] = (0.5 / 255, 1 / 255, 2 / 255, 4 / 255)
DEFAULT_N_IMAGES = 50
DEFAULT_TIMEOUT_S = 600


def eps_tag(eps: float) -> str:
    """'0.5_255'-style tag used in instance names and CSV rows."""
    v = eps * 255.0
    s = f'{v:.3g}'
    return f'{s}_255'


def make_argmax_spec(true_class: int, n_classes: int = N_CLASSES) -> list:
    """Unsafe region: argmax flips away from ``true_class``.

    Returns the pipeline's AND-of-OR group format: one group whose Hg
    is the K-1 disjunct list, matching the tinyimagenet_2024 /
    cifar100_2024 spec shape consumed by ``amls_bounded_union``.
    """
    Hg = []
    for j in range(n_classes):
        if j == true_class:
            continue
        G = np.zeros((1, n_classes))
        G[0, true_class] = 1.0
        G[0, j] = -1.0
        Hg.append(HalfSpace(G, np.zeros((1, 1))))
    return [{'dim': n_classes, 'Hg': Hg}]


def list_instances(
    n_images: int = DEFAULT_N_IMAGES,
    eps_list: Tuple[float, ...] = DEFAULT_EPS_LIST,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    variant: str = 'vanilla',
) -> List[Tuple[str, Callable, int]]:
    """(name, loader, timeout_s) triples, exp2 contract.

    Ordering is image-major then eps ascending, so ``--instance-idx``
    is stable when the eps grid is fixed. Loaders share one network
    object per variant (module-level cache) — safe because runners
    process instances sequentially. ``variant`` selects the model
    ('vanilla' torchvision weights or 'robust_linf4' Salman et al.)
    and the matching correctly-classified-image manifest.
    """
    records = selected_images(n_images, variant=variant)
    out = []
    for rec in records:
        for eps in eps_list:
            name = f"{rec['file']}+eps{eps_tag(eps)}"

            def _make(rec=rec, eps=eps, name=name):
                network = _cached_network(variant)
                x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
                assert x0.shape == (INPUT_DIM,)
                lb = np.clip(x0 - eps, 0.0, 1.0)
                ub = np.clip(x0 + eps, 0.0, 1.0)
                spec = make_argmax_spec(rec['class_idx'])
                return network, [(lb, ub)], spec, name

            out.append((name, _make, timeout_s))
    return out


_NET_CACHE: dict = {}


def _cached_network(variant: str = 'vanilla'):
    if variant not in _NET_CACHE:
        _NET_CACHE[variant] = load_network(variant)
    return _NET_CACHE[variant]
