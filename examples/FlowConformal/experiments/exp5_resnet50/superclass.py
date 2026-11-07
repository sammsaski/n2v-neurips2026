"""Dense superclass specifications over ResNet-50 (Plan-v2 Tier 1).

Two variants of "the image stays a dog", both single DENSE halfspaces
(mechanism B: CB pays ~q*||c||_1 where an adapted set pays ~q*||c||_2):

  * superclass_logit  (plan as written): outputs = raw logits. Unsafe
    iff  sum_G y - sum_notG y <= tau.  Row has +/-1 on all 1000 coords
    (canonical: logits carry no sum constraint), ||c||_1 = 1000,
    ||c||_2 = 31.6.
  * superclass_prob (softmax-confidence): outputs = softmax
    probabilities; unsafe iff  sum_G p <= tau  ("model is no longer
    >= tau confident the image is a dog"). Canonical minimal-L1
    encoding: +1 on the 118 dog coords only, ||c||_1 = 118,
    ||c||_2 = 10.9. tau = 0.5 by default.

Superclass G: the Restricted-ImageNet dog synsets, class indices
151..268 inclusive (118 classes) — the MadryLab-standard construct.

Sign convention (verified against dist_shift/tinyimagenet parses):
unsafe region = { y : G_row . y <= g }, per-sample safety margin
= G_row . y - g.

Instance rule (pre-registered): seed-47 permutation of the 1000
sample images -> correctly classified by vanilla ResNet-50 -> true
class in G -> first N.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
import torch

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    INPUT_DIM,
    ResNet50PixelSpace,
    load_manifest,
    preprocess_image,
    SAMPLE_IMAGES_DIR,
)
from examples.FlowConformal.experiments.exp5_resnet50.instance_generator import (
    DEFAULT_TIMEOUT_S,
    eps_tag,
)
from n2v.sets.halfspace import HalfSpace

DOG_CLASSES = tuple(range(151, 269))  # 118 classes, ImageNet dogs
N_CLASSES = 1000


class SoftmaxResNet50(ResNet50PixelSpace):
    """ResNet-50 whose verified output is the softmax probability
    vector — the deployed classifier interface for confidence specs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(super().forward(x), dim=-1)


def make_superclass_spec(mode: str, tau: float) -> HalfSpace:
    G_row = np.zeros((1, N_CLASSES))
    if mode == 'superclass_logit':
        G_row[0, :] = -1.0
        G_row[0, list(DOG_CLASSES)] = 1.0     # sum_G y - sum_notG y <= tau
    elif mode == 'superclass_prob':
        G_row[0, list(DOG_CLASSES)] = 1.0     # sum_G p <= tau
    else:
        raise ValueError(mode)
    return HalfSpace(G_row, np.array([[tau]]))


def selected_dog_images(n_images: int) -> list:
    man = load_manifest('vanilla')
    recs = man['images']
    out = []
    for i in man['permutation']:
        r = recs[i]
        if r['correct'] and r['class_idx'] in DOG_CLASSES:
            out.append(r)
            if len(out) == n_images:
                return out
    raise RuntimeError(f'only {len(out)} correct dog images available')


_NETS: dict = {}


def _network(mode: str):
    key = 'softmax' if mode == 'superclass_prob' else 'logit'
    if key not in _NETS:
        _NETS[key] = (SoftmaxResNet50('vanilla').eval()
                      if key == 'softmax'
                      else ResNet50PixelSpace('vanilla').eval())
    return _NETS[key]


def list_superclass_instances(
    n_images: int,
    eps_list: Tuple[float, ...],
    mode: str = 'superclass_prob',
    tau: 'float | None' = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> List[Tuple[str, Callable, int]]:
    if tau is None:
        tau = 0.5 if mode == 'superclass_prob' else 0.0
    spec = make_superclass_spec(mode, tau)
    recs = selected_dog_images(n_images)
    out = []
    for rec in recs:
        for eps in eps_list:
            # spec mode/tau live in the runner's benchmark column, not
            # the instance name (keeps the '+eps' split convention).
            name = f"{rec['file']}+eps{eps_tag(eps)}"

            def _make(rec=rec, eps=eps, name=name):
                network = _network(mode)
                x0 = preprocess_image(SAMPLE_IMAGES_DIR / rec['file'])
                assert x0.shape == (INPUT_DIM,)
                lb = np.clip(x0 - eps, 0.0, 1.0)
                ub = np.clip(x0 + eps, 0.0, 1.0)
                return network, [(lb, ub)], spec, name

            out.append((name, _make, timeout_s))
    return out
