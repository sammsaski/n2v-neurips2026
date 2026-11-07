"""ADDITIVE probe file (n2v NeurIPS'26 rebuttal, 2026-08-03) - safe to delete.

Loads the CB paper's released BiSeNet.onnx via the n2v campaign's converter
(alpha-beta-CROWN's own ONNX front-end cannot ingest its Resize operators),
replaces the converter's dynamic Resize modules with standard nn.Upsample at
statically measured sizes (so bound propagation sees textbook PyTorch ops),
and exposes a single-pixel 12-class head at the campaign's highest-margin
audited pixel. No existing file in either repository is modified.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[5]
_ONNX = str(Path.home() / 'v/data/rebuttal_assets/camvid_bisenet/BiSeNet.onnx')
_X0 = str(_REPO / 'examples/FlowConformal/experiments/exp11_seg/outputs'
          / 'abcrown_bisenet/x0.npy')
_TP = str(_REPO / 'third_party/onnx2torch')


class _StaticUp(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, *args, **kwargs):
        return F.interpolate(x, size=self.size, mode='bilinear',
                             align_corners=False)


def bisenet_pixel(py=467, px=375):
    if _TP not in sys.path:
        sys.path.insert(0, _TP)
    from onnx2torch import convert
    net = convert(_ONNX).eval()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x0 = torch.as_tensor(np.load(_X0)).unsqueeze(0)

    resizes = [(n, m) for n, m in net.named_modules()
               if 'resize' in type(m).__name__.lower()]
    sizes = {}
    hooks = [m.register_forward_hook(
        lambda mod, i, o, n=n: sizes.__setitem__(n, tuple(o.shape[-2:])))
        for n, m in resizes]
    with torch.no_grad():
        ref = net((x0 - mean) / std)
    for h in hooks:
        h.remove()
    for n, _ in resizes:
        parent = net
        *path, leaf = n.split('.')
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, leaf, _StaticUp(sizes[n]))
    with torch.no_grad():
        swapped = net((x0 - mean) / std)
    err = float((ref - swapped).abs().max())
    assert err < 1e-3, f'Resize swap changed outputs (max err {err})'

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer('m', mean)
            self.register_buffer('s', std)

        def forward(self, x):
            return self.net((x - self.m) / self.s)[:, :, py, px]

    w = W().eval()
    with torch.no_grad():
        v = w(x0)
    assert int(v.argmax()) == 11, f'unexpected argmax {int(v.argmax())}'
    print(f'[probe] model ready: {len(resizes)} Resize->Upsample swaps '
          f'{sizes}, pixel margin '
          f'{float(v[0].max() - sorted(v[0].tolist())[-2]):.2f}')
    return w


def bisenet_pixel_data(spec):
    X = torch.as_tensor(np.load(_X0)).unsqueeze(0).float()
    labels = torch.tensor([11], dtype=torch.int64)
    data_max = torch.ones(1, 3, 1, 1)
    data_min = torch.zeros(1, 3, 1, 1)
    ret_eps = torch.full((1, 3, 1, 1), 1.0 / 255)
    return X, labels, data_max, data_min, ret_eps


def bisenet_scale_surrogate(py=467, px=375):
    """SCALE surrogate: same architecture/resolutions/params as BiSeNet,
    with the two LiRPA-unsupported ops replaced by supported same-shape
    equivalents (bilinear Resize -> nearest Upsample; 3x3/s2 stem
    MaxPool -> 2x2/s2, output shape identical 180x240). NOT the released
    function - verdicts do not transfer; used ONLY to measure whether
    bound propagation scales to this network size. Disclosed as such."""
    if _TP not in sys.path:
        sys.path.insert(0, _TP)
    from onnx2torch import convert
    net = convert(_ONNX).eval()
    resizes = [(n, m) for n, m in net.named_modules()
               if 'resize' in type(m).__name__.lower()]
    static_sizes = {'Resize': (90, 120), 'Resize_1': (90, 120),
                    'Resize_2': (720, 960)}

    class _NearestUp(nn.Module):
        def __init__(self, size):
            super().__init__()
            self.size = size

        def forward(self, x, *a, **k):
            return F.interpolate(x, size=self.size, mode='nearest')

    for n, _ in resizes:
        parent = net
        *path, leaf = n.split('.')
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, leaf, _NearestUp(static_sizes[n]))
    for n, m in list(net.named_modules()):
        if isinstance(m, nn.MaxPool2d) and m.kernel_size != m.stride:
            parent = net
            *path, leaf = n.split('.')
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, nn.MaxPool2d(kernel_size=2, stride=2))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer('m', mean)
            self.register_buffer('s', std)

        def forward(self, x):
            return self.net((x - self.m) / self.s)[:, :, py, px]

    w = W().eval()
    x0 = torch.as_tensor(np.load(_X0)).unsqueeze(0)
    with torch.no_grad():
        v = w(x0)
    print(f'[scale-surrogate] ready; clean argmax {int(v.argmax())} '
          f'(function differs from released BiSeNet by design)')
    return w


def bisenet_scale_surrogate2(py=467, px=375):
    """Scale surrogate v2: scale_factor-form nearest upsampling (the form
    BoundResize accepts). Resize x2, Resize_2 x8; Resize_1 (23->90 rows,
    non-integral) becomes x4 + row-crop [1:91] (Slice). Same architecture
    scale as released BiSeNet; function differs by design (scale probe)."""
    if _TP not in sys.path:
        sys.path.insert(0, _TP)
    from onnx2torch import convert
    net = convert(_ONNX).eval()

    class _SF(nn.Module):
        def __init__(self, sf, crop_rows=None):
            super().__init__()
            self.sf, self.crop = sf, crop_rows

        def forward(self, x, *a, **k):
            y = F.interpolate(x, scale_factor=self.sf, mode='nearest')
            if self.crop is not None:
                y = y[:, :, self.crop[0]:self.crop[1], :]
            return y

    plan = {'Resize': _SF(2.0), 'Resize_1': _SF(4.0, (1, 91)),
            'Resize_2': _SF(8.0)}
    for n, m in list(net.named_modules()):
        if 'resize' in type(m).__name__.lower():
            parent = net
            *path, leaf = n.split('.')
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, plan[n])
        if isinstance(m, nn.MaxPool2d) and m.kernel_size != m.stride:
            parent = net
            *path, leaf = n.split('.')
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, nn.MaxPool2d(kernel_size=2, stride=2))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer('m', mean)
            self.register_buffer('s', std)

        def forward(self, x):
            return self.net((x - self.m) / self.s)[:, :, py, px]

    w = W().eval()
    x0 = torch.as_tensor(np.load(_X0)).unsqueeze(0)
    with torch.no_grad():
        v = w(x0)
    print(f'[scale-surrogate-v2] ready; clean argmax {int(v.argmax())}')
    return w


class _SepResize(nn.Module):
    """Exact separable re-expression of a fixed bilinear Resize as two
    constant-weight Linear maps (row mix, then column mix)."""

    def __init__(self, Rh, Rw):
        super().__init__()
        self.lin_h = nn.Linear(Rh.shape[1], Rh.shape[0], bias=False)
        self.lin_w = nn.Linear(Rw.shape[1], Rw.shape[0], bias=False)
        with torch.no_grad():
            self.lin_h.weight.copy_(Rh)
            self.lin_w.weight.copy_(Rw)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, *a, **k):
        y = self.lin_h(x.transpose(-1, -2)).transpose(-1, -2)
        return self.lin_w(y)


class _MaxPool3s2Exact(nn.Module):
    """Exact 3x3/stride-2/pad-1 maxpool as pad + 9 offset stride-2
    identity convs + ReLU-chain max: max(a,b) = a + relu(b - a)."""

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


def _extract_sep_matrices(mod, h_in, w_in, h_out, w_out):
    """Probe a Resize module with row/column indicators to recover its
    exact separable interpolation matrices (sizes passed explicitly,
    as the graph would)."""
    sz = torch.tensor([1, 1, h_out, w_out], dtype=torch.int64)
    def run(t):
        return mod(t, torch.empty(0), torch.empty(0), sz)
    with torch.no_grad():
        rows = torch.zeros(h_in, 1, h_in, w_in)
        for j in range(h_in):
            rows[j, 0, j, :] = 1.0
        out_r = torch.cat([run(rows[j:j + 1]) for j in range(h_in)])
        Rh = out_r[:, 0, :, 0].T.contiguous()
        cols = torch.zeros(w_in, 1, h_in, w_in)
        for j in range(w_in):
            cols[j, 0, :, j] = 1.0
        out_c = torch.cat([run(cols[j:j + 1]) for j in range(w_in)])
        Rw = out_c[:, 0, 0, :].T.contiguous()
    return Rh, Rw


def bisenet_exact(py=467, px=375):
    """EXACT re-expression of the released BiSeNet using only
    LiRPA-supported operators. Equivalence gated inside: argmax equality
    at ALL 691,200 pixels + max logit deviation threshold, on the real
    image and perturbed samples. Verdicts on this model ARE verdicts on
    the released function (up to float reassociation, measured below)."""
    if _TP not in sys.path:
        sys.path.insert(0, _TP)
    from onnx2torch import convert
    ref = convert(_ONNX).eval()
    net = convert(_ONNX).eval()

    in_shapes = {'Resize': (45, 60), 'Resize_1': (23, 30),
                 'Resize_2': (90, 120)}
    out_shapes = {'Resize': (90, 120), 'Resize_1': (90, 120),
                  'Resize_2': (720, 960)}
    for n, m in list(net.named_modules()):
        if 'resize' in type(m).__name__.lower():
            h, w = in_shapes[n]
            ref_mod = dict(ref.named_modules())[n]
            ho, wo = out_shapes[n]
            Rh, Rw = _extract_sep_matrices(ref_mod, h, w, ho, wo)
            parent = net
            *path, leaf = n.split('.')
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, _SepResize(Rh, Rw))
        if isinstance(m, nn.MaxPool2d):
            parent = net
            *path, leaf = n.split('.')
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, _MaxPool3s2Exact(64))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x0 = torch.as_tensor(np.load(_X0)).unsqueeze(0)

    # equivalence gate: real image + 2 in-ball perturbed samples
    gen = torch.Generator().manual_seed(0)
    tests = [x0] + [torch.clamp(x0 + (torch.rand(x0.shape,
             generator=gen) * 2 - 1) / 255, 0, 1) for _ in range(2)]
    worst = 0.0
    for t in tests:
        with torch.no_grad():
            yr = ref((t - mean) / std)
            ye = net((t - mean) / std)
        d = float((yr - ye).abs().max())
        worst = max(worst, d)
        am_eq = bool((yr.argmax(1) == ye.argmax(1)).all())
        assert am_eq, 'argmax mismatch somewhere in 691,200 pixels'
    assert worst < 1e-3, f'max deviation {worst}'
    print(f'[exact] EQUIVALENCE PASSED: argmax identical at all 691,200 '
          f'pixels on {len(tests)} inputs; max |logit dev| = {worst:.2e}')

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer('m', mean)
            self.register_buffer('s', std)

        def forward(self, x):
            return self.net((x - self.m) / self.s)[:, :, py, px]

    w = W().eval()
    with torch.no_grad():
        v = w(x0)
    print(f'[exact] pixel head ready; argmax {int(v.argmax())}, margin '
          f'{float(v[0].max() - sorted(v[0].tolist())[-2]):.3f}')
    return w
