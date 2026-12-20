import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.take_along import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["dispatches"].get("take_along/cpu_reference"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x, i):
        return torch.take_along_dim(x, i).cuda()
    args = (torch.ones(8, 2), torch.tensor([4, 1]))
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "take_along/cpu_reference" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_broadcast_table():
    x = torch.randn(1, 4)
    i = torch.tensor([[3, 2], [2, 2], [0, 1]])
    run = torch.compile(case, backend=RelocBackend(), fullgraph=True)
    torch.testing.assert_close(run(x, i), case(x, i))
    i[2, 1] = -1
    torch.testing.assert_close(run(x, i), case(x, i))
    i[2, 1] = 4
    torch.testing.assert_close(run(x, i), case(x, i))
