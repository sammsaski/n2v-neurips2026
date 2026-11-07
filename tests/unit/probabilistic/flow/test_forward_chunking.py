"""Chunked-forward equivalence: ``_forward(net, x, batch_size=k)`` must
produce the same outputs as the legacy single-call path for any chunk
size, so enabling ``forward_batch_size`` on large-input networks cannot
change any downstream number.

Equality bar: ``allclose`` at float32 tolerances, not bit-identity —
BLAS/cuBLAS select different GEMM kernel paths per batch shape, so
bitwise equality across batch sizes is not promised by torch (the
pre-existing chunked wrapper in ``baselines/_common.py`` has the same
property).
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.probabilistic.verify_flow import _forward


def _small_net(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(12, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 5),
    )
    net.eval()
    return net


@pytest.mark.parametrize('batch_size', [1, 3, 7, 100, 1000])
def test_chunked_matches_unchunked(batch_size):
    net = _small_net()
    x = torch.randn(101, 12, generator=torch.Generator().manual_seed(1))
    y_full = _forward(net, x)
    y_chunk = _forward(net, x, batch_size=batch_size)
    assert y_chunk.shape == y_full.shape
    assert torch.allclose(y_chunk, y_full, rtol=1e-5, atol=1e-6)


def test_default_is_unchunked_single_call():
    """batch_size=None must take the legacy single-call path."""
    calls = []

    class Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 2)

        def forward(self, x):
            calls.append(x.shape[0])
            return self.lin(x)

    net = Recorder().eval()
    x = torch.randn(50, 4)
    _forward(net, x)
    assert calls == [50]
    calls.clear()
    _forward(net, x, batch_size=20)
    assert calls == [20, 20, 10]


def test_chunked_numpy_input_and_dtype():
    net = _small_net()
    x_np = np.random.default_rng(2).normal(size=(33, 12))
    y_full = _forward(net, x_np)
    y_chunk = _forward(net, x_np, batch_size=8)
    assert torch.allclose(y_chunk, y_full, rtol=1e-5, atol=1e-6)
    assert y_chunk.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_chunked_matches_unchunked_cuda():
    net = _small_net().cuda()
    x = torch.randn(101, 12, generator=torch.Generator().manual_seed(3))
    y_full = _forward(net, x)
    y_chunk = _forward(net, x, batch_size=16)
    assert y_full.device.type == 'cuda'
    assert y_chunk.device.type == 'cuda'
    assert torch.allclose(y_chunk, y_full, rtol=1e-5, atol=1e-6)
