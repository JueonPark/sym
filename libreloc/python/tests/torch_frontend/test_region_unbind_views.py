import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.unbind_views import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("unbind_views"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x):
        return x[0].cuda()
    args = (torch.randn(8, 4),)
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "unbind_views" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_packed_kv_lifetime():
    x = torch.randn(3, 2, 16, 32).transpose(-1, -2)
    backend = RelocBackend()
    a, b, c = torch.compile(case, backend=backend)(x)
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert b.storage_offset() == x.stride(0)
    del a, c
    torch.testing.assert_close(b.cpu(), x[1], check_stride=True)
    torch.testing.assert_close(b.argmax(-1).cpu(), x[1].argmax(-1))


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("fn", [
    lambda x: x.unbind(-1)[2].cuda(),
    lambda x: x[:0].cuda().unbind(),
])
def test_boundaries(fn):
    backend = RelocBackend()
    x = torch.randn(8, 4)
    actual = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, fn(x), check_stride=True, equal_nan=True)
    backend.close()
