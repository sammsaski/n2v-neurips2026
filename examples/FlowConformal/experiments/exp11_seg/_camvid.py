"""CamVid/BiSeNet assets + the four pilot perturbation families.

Model: the Clipping-Block paper's own BiSeNet.onnx (their exact
published weights, benchmarks/CamVid in their repo), input 1x3x720x960,
RGB/255 then ImageNet normalisation, output 12-class logit field.

Families (theta -> [0,1] image -> normalise -> net), all differentiable:
  darkening   their adversary exactly: r' pixels with all channels
              > 150/255 (frozen per image, seeded), each channel value
              ranging over [0, x_c - 5/255]; theta = per-channel
              lambda in [0,1]^r mapped to that interval.
  photometric brightness/contrast/gamma/saturation/RGB gains (7 params)
  blur        defocus radius + motion-blur (angle, magnitude) (3 params)
  geophoto    the exp9 11-param compound nuisance (rot/scale/trans +
              photometrics) at CamVid resolution.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ASSETS = Path.home() / 'v' / 'data' / 'rebuttal_assets' / 'camvid_bisenet'
_SEED = 47
H, W = 720, 960
N_CLASSES = 12
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_bisenet() -> nn.Module:
    """Their ONNX -> torch (repo-patched onnx2torch), eval, cuda."""
    from onnx2torch import convert
    net = convert(str(ASSETS / 'BiSeNet.onnx')).eval()
    return net


def find_test_images(n=20):
    """CamVid test-split images at 960x720 from the downloaded zip."""
    for sub in ('CamVid/test', 'test'):
        d = ASSETS / sub
        if d.is_dir():
            return sorted(d.glob('*.png'))[:n]
    raise FileNotFoundError(f'no test split under {ASSETS}')


def load_image(path) -> np.ndarray:
    """-> float32 [0,1], (3, H, W)."""
    from PIL import Image
    img = Image.open(path).convert('RGB').resize((W, H), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


# ---------------- family parameter boxes ----------------

def family_box(family: str, sf: float = 1.0, r_dark: int = 48):
    if family == 'darkening':
        # theta in [0,1]^r; mapped per-channel to [0, x_c - 5/255]
        return np.zeros(r_dark), np.ones(r_dark)
    if family == 'photometric':
        c = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        h = np.array([0.02, 0.03, 0.03, 0.05, 0.02, 0.02, 0.02]) * sf
        return c - h, c + h
    if family == 'blur':
        # defocus sigma [0, 1.5px], motion magnitude [0, 2.5px], angle
        lo = np.array([0.0, 0.0, 0.0])
        hi = np.array([1.5 * sf, 2.5 * sf, np.pi])
        return lo, hi
    if family == 'geophoto':
        c = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
                      1.0, 1.0, 1.0])
        h = np.array([5.0, 0.02, 0.02, 0.02, 0.02, 0.03, 0.03, 0.05,
                      0.02, 0.02, 0.02]) * sf
        return c - h, c + h
    raise ValueError(family)


class CamVidNuisanceNet(nn.Module):
    """theta (B, d) -> BiSeNet logits (B, 12, H, W) of the perturbed
    image. `family` picks the transform. For 'darkening', the pixel
    selection (their >150/255-all-channels rule) is frozen per image
    with a fixed seed, matching their protocol."""

    def __init__(self, net, image_chw: np.ndarray, family: str,
                 r_dark: int = 48, seed: int = _SEED):
        super().__init__()
        self.net = net
        self.family = family
        img = torch.as_tensor(image_chw, dtype=torch.float32)
        self.register_buffer('img', img.unsqueeze(0))
        self.register_buffer('mean', _MEAN)
        self.register_buffer('std', _STD)
        self.register_buffer('lum', torch.tensor([0.299, 0.587, 0.114]
                                                 ).view(1, 3, 1, 1))
        if family == 'darkening':
            bright = (image_chw > 150.0 / 255.0).all(axis=0)
            ys, xs = np.nonzero(bright)
            rng = np.random.default_rng(seed)
            k = min(r_dark // 3, len(ys))
            sel = rng.choice(len(ys), size=k, replace=False)
            self.register_buffer('dark_y', torch.as_tensor(ys[sel]))
            self.register_buffer('dark_x', torch.as_tensor(xs[sel]))
            self.n_dark_px = k

    def _apply_darkening(self, theta):
        B = theta.shape[0]
        x = self.img.expand(B, -1, -1, -1).clone()
        vals = x[:, :, self.dark_y, self.dark_x]        # (B, 3, k)
        t = theta.view(B, 3, -1)                        # (B, 3, k)
        # theta=0 -> full darkening (0); theta=1 -> x_c - 5/255
        x[:, :, self.dark_y, self.dark_x] = t * (vals - 5.0 / 255.0
                                                 ).clamp(min=0.0)
        return x

    def _apply_photometric(self, x, p):
        B = x.shape[0]
        b, con, gam, sat = (p[:, i].view(B, 1, 1, 1) for i in range(4))
        gain = p[:, 4:7].view(B, 3, 1, 1)
        x = x + b
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mu) * con + mu
        x = x.clamp(1e-4, 1.0) ** gam
        grey = (x * self.lum).sum(dim=1, keepdim=True)
        x = grey + (x - grey) * sat
        return (x * gain).clamp(0.0, 1.0)

    def _apply_blur(self, x, sig, mag, ang):
        B = x.shape[0]
        # separable Gaussian defocus, radius sig (per-sample)
        k = 7
        r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
        s = sig.view(B, 1).clamp(min=1e-3)
        g = torch.exp(-(r.view(1, k) ** 2) / (2 * s ** 2))
        g = g / g.sum(dim=1, keepdim=True)               # (B, k)
        xf = x.reshape(1, B * 3, H, W)
        kx = g.repeat_interleave(3, 0).view(B * 3, 1, 1, k)
        ky = kx.transpose(2, 3)
        xf = F.conv2d(F.pad(xf, (k // 2,) * 4, mode='replicate'),
                      kx, groups=B * 3)
        xf = F.conv2d(xf, ky, groups=B * 3)
        x = xf.view(B, 3, H, W)
        # motion blur: 5-tap line kernel of length mag at angle ang
        taps = 5
        tpos = torch.linspace(-0.5, 0.5, taps, device=x.device)
        dx = (mag.view(B, 1) * torch.cos(ang.view(B, 1)) * tpos)
        dy = (mag.view(B, 1) * torch.sin(ang.view(B, 1)) * tpos)
        acc = torch.zeros_like(x)
        base_y, base_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device), indexing='ij')
        for t in range(taps):
            gx = base_x.unsqueeze(0) + 2 * dx[:, t].view(B, 1, 1) / W
            gy = base_y.unsqueeze(0) + 2 * dy[:, t].view(B, 1, 1) / H
            grid = torch.stack([gx, gy], dim=-1)
            acc = acc + F.grid_sample(x, grid, mode='bilinear',
                                      padding_mode='border',
                                      align_corners=False)
        return acc / taps

    def _apply_geo(self, x, g):
        B = x.shape[0]
        rot = g[:, 0] * torch.pi / 180.0
        sc, tx, ty = g[:, 1], g[:, 2], g[:, 3]
        cos, sin = torch.cos(rot), torch.sin(rot)
        inv = 1.0 / sc
        m = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype)
        m[:, 0, 0] = cos * inv
        m[:, 0, 1] = sin * inv * H / W
        m[:, 1, 0] = -sin * inv * W / H
        m[:, 1, 1] = cos * inv
        m[:, 0, 2] = -(cos * inv * tx + sin * inv * ty) * 2
        m[:, 1, 2] = -(-sin * inv * tx + cos * inv * ty) * 2
        grid = F.affine_grid(m, (B, 3, H, W), align_corners=False)
        return F.grid_sample(x, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=False)

    def transform(self, theta):
        if theta.dim() == 1:
            theta = theta.unsqueeze(0)
        B = theta.shape[0]
        if self.family == 'darkening':
            return self._apply_darkening(theta)
        x = self.img.expand(B, -1, -1, -1)
        if self.family == 'photometric':
            return self._apply_photometric(x, theta)
        if self.family == 'blur':
            return self._apply_blur(x, theta[:, 0], theta[:, 1],
                                    theta[:, 2])
        if self.family == 'geophoto':
            x = self._apply_geo(x, theta[:, :4])
            return self._apply_photometric(x, theta[:, 4:])
        raise ValueError(self.family)

    def geo_params(self, theta):
        return theta[:, :4] if self.family == 'geophoto' else None

    def forward(self, theta):
        x = self.transform(theta)
        return self.net((x - self.mean) / self.std)


def warp_back(logits, geo):
    """Inverse of _apply_geo on a logit FIELD (B, C, H, W): apply the
    forward transform's inverse so verdicts read in the canonical
    frame. Returns (warped_logits, valid_mask)."""
    B = logits.shape[0]
    rot = geo[:, 0] * torch.pi / 180.0
    sc, tx, ty = geo[:, 1], geo[:, 2], geo[:, 3]
    cos, sin = torch.cos(rot), torch.sin(rot)
    m = torch.zeros(B, 2, 3, device=logits.device, dtype=logits.dtype)
    m[:, 0, 0] = cos * sc
    m[:, 0, 1] = -sin * sc * H / W
    m[:, 1, 0] = sin * sc * W / H
    m[:, 1, 1] = cos * sc
    m[:, 0, 2] = tx * 2
    m[:, 1, 2] = ty * 2
    grid = F.affine_grid(m, (B, logits.shape[1], H, W),
                         align_corners=False)
    out = F.grid_sample(logits, grid, mode='bilinear',
                        padding_mode='zeros', align_corners=False)
    ones = torch.ones(B, 1, H, W, device=logits.device)
    mask = F.grid_sample(ones, grid, mode='bilinear',
                         padding_mode='zeros',
                         align_corners=False) > 0.999
    return out, mask
