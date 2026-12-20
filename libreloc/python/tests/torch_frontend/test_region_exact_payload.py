import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.exact_payload import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("exact_payload"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x):
        return x.cuda()
    args = (torch.arange(64, dtype=torch.int32),)
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "exact_payload" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.uint8, torch.bool])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_layout_and_identity(dtype, device):
    lo, hi = (False, True) if dtype == torch.bool else (torch.iinfo(dtype).min, torch.iinfo(dtype).max)
    x = torch.tensor([0, lo, hi, 1, 0, hi, lo], device=device, dtype=dtype)[1:].view(2, 3)
    dest = "cuda" if device == "cpu" else "cpu"

    def move(t):
        return t.transpose(0, 1).contiguous().to(dest), t.to(dest)

    backend = RelocBackend(compute_backend="inductor")
    result = torch.compile(move, backend=backend, fullgraph=True, dynamic=False)(x)
    torch.testing.assert_close(result, move(x), check_stride=True, rtol=0, atol=0)
    stats = backend.stats()
    assert stats["dispatches"] == {"exact_payload": 1}
    assert stats["region_bytes"] == x.nbytes
    backend.close()
