import pytest
import torch

from reloc_torch import RelocBackend


@pytest.mark.gpu
@torch.no_grad()
def test_pinned_weight_upload():
    backend = RelocBackend(compute_backend="inductor")
    run = torch.compile(lambda x: x.to("cuda", non_blocking=True) + 1,
                        backend=backend, fullgraph=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = []
        for i in range(10):
            x = torch.full((512, 512), float(i), pin_memory=True)
            results.append(run(x))
            del x
        for i, result in enumerate(results):
            assert result.eq(i + 1).all()
        assert backend.stats()["dispatches"]["pinned_copy_async"] == 10
        assert run(torch.zeros(512, 512)).eq(1).all()
        assert backend.stats()["fallbacks"]["requires_pinned_contiguous"] == 1
    backend.close()
