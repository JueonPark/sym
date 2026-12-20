import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.batch_stack import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("batch_stack"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(a, b):
        u = a.cuda()
        return torch.stack([u, b.cuda()]), u
    args = (torch.ones(4), torch.zeros(4))
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "batch_stack" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("fn", [
    lambda x: torch.stack([x.cuda(), x.cuda()], dim=-1),
    lambda x: torch.stack([x.cuda(), x.cuda()]).ne(0),
])
def test_boundaries(fn):
    backend = RelocBackend()
    x = torch.randn(8, 4)
    actual = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(actual, fn(x), check_stride=True, equal_nan=True)
    backend.close()
