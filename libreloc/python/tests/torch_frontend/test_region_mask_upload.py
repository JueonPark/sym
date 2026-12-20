import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.mask_upload import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("mask_upload"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x, m):
        return x.masked_fill_(m, 2.).cuda()
    args = (torch.ones(3, 2), torch.ones(3, 1, dtype=torch.bool))
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "mask_upload" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_mask_and_input_preserved():
    run = torch.compile(case, backend=RelocBackend(), fullgraph=True)
    x = torch.tensor([[float("nan"), 2.], [1., float("inf")]])
    for bit in (True, False):
        mask = torch.full((2, 1), bit)
        torch.testing.assert_close(run(x, mask), case(x, mask), equal_nan=True)
        assert x[0, 0].isnan() and mask.eq(bit).all()
