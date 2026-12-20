import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.slice_window import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True, dynamic=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("slice_window"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x):
        return x[[1, 2]].cuda()
    args = (torch.randn(4, 3),)
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "slice_window" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("fn", [
    lambda x: x[-80:100:2].cuda(),
    lambda x: x[:0].cuda(),
    lambda x: torch.ops.aten.slice.Tensor(x, 0, 1, 7, 2).cuda(),
    lambda x: (x[2:], x[2:].cuda()),
])
def test_boundaries(fn):
    backend = RelocBackend()
    x = torch.randn(8, 4)
    actual = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, fn(x), check_stride=True, equal_nan=True)
    backend.close()
