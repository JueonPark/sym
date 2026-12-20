import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.narrow_window import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("narrow_window"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x):
        return x[1:].cuda()
    args = (torch.randn(8, 4),)
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "narrow_window" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("fn", [
    lambda x: x.narrow(0, 8, 0).cuda(),
    lambda x: x.narrow(-1, -2, 2).cuda(),
])
def test_boundaries(fn):
    backend = RelocBackend()
    x = torch.randn(8, 4)
    actual = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, fn(x), check_stride=True, equal_nan=True)
    backend.close()
