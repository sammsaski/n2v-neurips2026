"""ADDITIVE probe (n2v rebuttal, 2026-08-03) - safe to delete.

Semantify-NN-style EXACT semantic-layer encoding of the photometric
subfamily of our compound-nuisance benchmark (the 6 parameters linear/
supported in theta: brightness, contrast, saturation, 3 channel gains;
gamma and the 3 geometric parameters have no sound encoding - DeepG /
Semantify-NN's published frontier is 1-2 transform parameters on
MNIST/CIFAR-scale networks). Composite: theta(6) -> transformed image
(exact linear form + Clip + Mul ops) -> torchvision ResNet-50 with its
stem maxpool re-expressed exactly in supported ops (ReLU-chain max,
validated construction). Verification input box = the benchmark's
theta box at scale 1.0. No file of either tool is modified.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_IMG = str(Path.home() / 'v/data/rebuttal_assets/imagenet-sample-images')
_IMG_FILE = 'n03160309_dam.JPEG'
_CLASS = 525
_N2V = str(Path(__file__).resolve().parents[5])
# theta box at scale 1.0: b, con, sat, g1, g2, g3
_LB = np.array([-0.02, 0.97, 0.95, 0.98, 0.98, 0.98], dtype=np.float32)
_UB = np.array([0.02, 1.03, 1.05, 1.02, 1.02, 1.02], dtype=np.float32)


class _MaxPool3s2Exact(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1, stride=2,
                              groups=channels, bias=False)
        with torch.no_grad():
            self.conv.weight.fill_(1.0)
        self.conv.weight.requires_grad_(False)

    def forward(self, x):
        xp = F.pad(x, (1, 1, 1, 1), value=-10.0)
        h_out = (xp.shape[-2] - 3) // 2 + 1
        w_out = (xp.shape[-1] - 3) // 2 + 1
        m = None
        for di in range(3):
            for dj in range(3):
                t = self.conv(xp[:, :, di:, dj:])[:, :, :h_out, :w_out]
                m = t if m is None else m + F.relu(t - m)
        return m


def _load_x0():
    if _N2V not in sys.path:
        sys.path.insert(0, _N2V)
    from examples.FlowConformal.experiments.exp5_resnet50._assets import (
        preprocess_image, SAMPLE_IMAGES_DIR)
    x0 = preprocess_image(SAMPLE_IMAGES_DIR / _IMG_FILE)
    return torch.as_tensor(x0, dtype=torch.float32).reshape(1, 3, 224, 224)


def resnet50_photometric():
    from torchvision.models import ResNet50_Weights, resnet50
    base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).eval()
    ref_logits = None
    x0 = _load_x0()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        ref_logits = base((x0 - mean) / std)
    base.maxpool = _MaxPool3s2Exact(64)
    with torch.no_grad():
        new_logits = base((x0 - mean) / std)
    d = float((ref_logits - new_logits).abs().max())
    assert int(ref_logits.argmax()) == int(new_logits.argmax()) == _CLASS
    assert d < 1e-3, f'maxpool re-expression deviation {d}'
    print(f'[photo] maxpool re-expression ok (max logit dev {d:.2e})')

    mu0 = float(x0.mean())
    D = (x0 - mu0)                       # constant image
    lum = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)

    class Composite(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = base
            self.register_buffer('D', D)
            self.register_buffer('lum', lum)
            self.register_buffer('m', mean)
            self.register_buffer('s', std)
            self.mu0 = mu0

        def forward(self, th):               # th: (B, 6)
            b = th[:, 0].view(-1, 1, 1, 1)
            con = th[:, 1].view(-1, 1, 1, 1)
            sat = th[:, 2].view(-1, 1, 1, 1)
            gain = th[:, 3:6].view(-1, 3, 1, 1)
            x = self.D * con + self.mu0 + b          # bright+contrast, exact
            x = torch.clamp(x, 1e-4, 1.0)            # (gamma fixed at 1)
            grey = (x * self.lum).sum(dim=1, keepdim=True)
            x = grey + (x - grey) * sat
            x = torch.clamp(x * gain, 0.0, 1.0)
            return self.net((x - self.m) / self.s)

    w = Composite().eval()
    with torch.no_grad():
        v = w(torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]]))
    assert int(v.argmax()) == _CLASS
    print(f'[photo] composite ready; clean argmax {_CLASS}, top-1 margin '
          f'{float(v[0].max() - sorted(v[0].tolist())[-2]):.3f}')
    return w


def resnet50_photometric_data(spec):
    X = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    labels = torch.tensor([_CLASS], dtype=torch.int64)
    data_max = torch.as_tensor(_UB).unsqueeze(0)
    data_min = torch.as_tensor(_LB).unsqueeze(0)
    return X, labels, data_max, data_min, None
