"""Affine-parameter wrapper for the top-5 Tier-1 experiment (Plan v3).

The verified network maps transform parameters
    theta = (rot_deg, scale, tx, ty)  in R^4
to ResNet-50 logits of the transformed image. The input set is the
H2V-style parameter box (e.g. R10/S5/T5: rot in [-10, 10] deg, scale
in [0.95, 1.05], tx, ty in [-0.05, 0.05] of image size). Sampling
theta uniformly over the box is the pipeline's W, unchanged.

Differentiable end-to-end (affine_grid + grid_sample, bilinear,
zeros padding — pre-registered), so gradient falsifiers work; the
4-dim parameter space additionally admits dense grid falsification
for near-exhaustive ground truth.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from examples.FlowConformal.experiments.exp5_resnet50._assets import (
    _CROP, ResNet50PixelSpace, preprocess_image, SAMPLE_IMAGES_DIR,
)


def param_box(rot_deg: float, scale_pct: float, trans_pct: float):
    """(lb, ub) for theta = (rot, scale, tx, ty), physical units."""
    lb = np.array([-rot_deg, 1 - scale_pct / 100.0,
                   -trans_pct / 100.0, -trans_pct / 100.0])
    ub = np.array([+rot_deg, 1 + scale_pct / 100.0,
                   +trans_pct / 100.0, +trans_pct / 100.0])
    return lb, ub


class AffineParamResNet50(nn.Module):
    """theta (batch, 4) -> logits (batch, 1000) of the transformed image."""

    def __init__(self, image_flat: np.ndarray, variant: str = 'vanilla'):
        super().__init__()
        base = ResNet50PixelSpace(variant)
        self.net = base.net
        self.register_buffer('mean', base.mean)
        self.register_buffer('std', base.std)
        img = torch.as_tensor(image_flat, dtype=torch.float32
                              ).reshape(1, 3, _CROP, _CROP)
        self.register_buffer('img', img)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        B = theta.shape[0]
        rot = theta[:, 0] * torch.pi / 180.0
        sc = theta[:, 1]
        tx, ty = theta[:, 2], theta[:, 3]
        cos, sin = torch.cos(rot), torch.sin(rot)
        # affine_grid convention: output-normalized coords in [-1, 1];
        # rows map output -> input. Inverse-of-(rotate, scale, shift):
        # sample input at  R(-rot)/sc @ (p - t).
        inv = 1.0 / sc
        m = torch.zeros(B, 2, 3, device=theta.device, dtype=theta.dtype)
        m[:, 0, 0] = cos * inv
        m[:, 0, 1] = sin * inv
        m[:, 1, 0] = -sin * inv
        m[:, 1, 1] = cos * inv
        # translation in normalized coords (2*pct since span is 2)
        m[:, 0, 2] = -(cos * inv * tx + sin * inv * ty) * 2
        m[:, 1, 2] = -(-sin * inv * tx + cos * inv * ty) * 2
        grid = F.affine_grid(m, (B, 3, _CROP, _CROP), align_corners=False)
        x = F.grid_sample(self.img.expand(B, -1, -1, -1), grid,
                          mode='bilinear', padding_mode='zeros',
                          align_corners=False)
        x = (x - self.mean) / self.std
        return self.net(x)


def top5_margin(y: torch.Tensor, true_class: int) -> torch.Tensor:
    """Per-sample safety margin: y_c minus the 5th-largest competitor.
    unsafe iff margin <= 0 (at least 5 classes reach y_c)."""
    yc = y[:, true_class]
    comp = torch.cat([y[:, :true_class], y[:, true_class + 1:]], dim=1)
    fifth = comp.topk(5, dim=1).values[:, 4]
    return yc - fifth
