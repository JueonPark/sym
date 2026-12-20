import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.dynamic_pad import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True, dynamic=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("dynamic_pad"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_reuse_and_crop():
    backend = RelocBackend()
    run = torch.compile(case, backend=backend, dynamic=True, fullgraph=True)
    for n in (8, 10, 12, 16):
        args = torch.randn(3, 7, n), torch.randn(3, 7, 12)
        torch.testing.assert_close(run(*args), case(*args))
    assert backend.stats()["dynamo_compiles"] < 4
    assert backend.stats()["fallbacks"]["negative_pad"] == 1
