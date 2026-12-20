import pytest
import torch
from reloc_torch import RelocBackend
from reloc_torch.byte_placement import DownloadPolicy


def test_budget():
    choice, rows = DownloadPolicy(scratch=0).choose(64)
    assert choice["split"] == "float16"
    assert rows[-1]["rejection"] == "scratch_limit"


@pytest.mark.gpu
@pytest.mark.parametrize("first,scale", [(True, 255), (False, 73)])
@torch.no_grad()
def test_all_half(first, scale):
    def fn(x):
        t = x.cpu() if first else x
        y = (t.float().clamp(0, 1) * scale).round().to(torch.uint8)
        return y if first else y.cpu()

    backend = RelocBackend(compute_backend="inductor")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(65536, device="cuda").short().view(torch.half)
        if not first:
            x = x.reshape(16, 64, 64)
        run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        y = run(x)
        run(torch.zeros_like(x))
        assert torch.equal(y, fn(x)) and not y.is_pinned()
        assert backend.stats()["dispatches"]["selected_triton_pack"] == 2
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_escape():
    def fn(x):
        y = x.cpu().float()
        return (y.clamp(0, 1) * 255).round().to(torch.uint8), y

    backend = RelocBackend()
    x = torch.randn(16, device="cuda", dtype=torch.half)
    torch.testing.assert_close(torch.compile(fn, backend=backend)(x), fn(x))
    assert "selected_triton_pack" not in backend.stats()["dispatches"]
