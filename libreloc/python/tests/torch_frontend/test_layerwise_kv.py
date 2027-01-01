"""Bounded, append-only KV offload at the boundary between decoder layers."""
import pytest
import torch

from reloc_torch.fast import FastTransfers, KVCacheSwap
from reloc_torch.memory import MemoryBudgetError


@pytest.fixture
def swap(cuda_device):
    with FastTransfers(cuda_device, contexts=1, max_scratch_bytes=1 << 20) as owner:
        yield KVCacheSwap(owner, 2, 8, dtype="bfloat16")


def packed():
    return torch.randn(12, 11, 2, 8, pin_memory=True, dtype=torch.bfloat16)


@pytest.mark.gpu
@pytest.mark.parametrize("group,prefetch", [(1, True), (2, True), (2, False), (6, False)])
def test_kv_growth_and_retained_outputs(swap, group, prefetch):
    prefix = packed()
    original = prefix.clone()
    expected = list(original.transpose(1, 2).unbind())
    retained = []
    with torch.inference_mode(), swap.layerwise(prefix, group_layers=group, max_new_tokens=5,
                                                prefetch=prefetch) as cache:
        for n in (3, 1, 1):
            with torch.cuda.stream(torch.cuda.Stream()), cache.step(n):
                for layer in range(6):
                    pair = torch.randn(2, 2, 8, n, dtype=prefix.dtype).transpose(2, 3)
                    k, v = pair.cuda(non_blocking=True)
                    actual = cache.update(layer, k, v)
                    for i, result in enumerate(actual):
                        j = 2 * layer + i
                        expected[j] = torch.cat([expected[j], pair[i]], dim=1)
                        retained.append((result, expected[j]))
                last = torch.cuda.current_stream().record_event()
            torch.cuda.current_stream().wait_event(last)
        with pytest.raises(MemoryBudgetError), cache.step(1):
            pytest.fail("over budget")
        swap.drain()
        for result, reference in retained:
            assert torch.equal(result.cpu().view(torch.int16), reference.view(torch.int16))
        row = prefix.nbytes // 11
        stats = cache.stats()
        assert stats["h2d_bytes"] == row * (11 + 14 + 15)
        assert stats["d2h_bytes"] == row * 5
        assert stats["d2h_copies"] == 3 * (6 // group)
        assert stats["h2d_copies"] == 5 * (6 // group)
        assert stats["device_bytes"] == row * 16 * min(2 * group, 6) // 6
        assert cache.length == 16
        assert torch.equal(prefix, original)
    with pytest.raises(RuntimeError, match="closed"), cache.step(1):
        pytest.fail("closed")


@pytest.mark.gpu
def test_kv_admission_and_cancel(swap):
    prefix = packed()
    for bad in (prefix[:-1], prefix[:, :-1], prefix.float(), prefix.transpose(1, 2),
                torch.empty_like(prefix, pin_memory=False)):
        with pytest.raises(ValueError):
            swap.layerwise(bad, group_layers=2, max_new_tokens=3)
    for bad in (True, 0, 4):
        with pytest.raises(ValueError):
            swap.layerwise(prefix, group_layers=bad, max_new_tokens=3)
    with pytest.raises(MemoryBudgetError):
        swap.layerwise(prefix, group_layers=2, max_new_tokens=3, max_pinned_bytes=prefix.nbytes)
    with pytest.raises(MemoryBudgetError):
        swap.layerwise(prefix, group_layers=2, max_new_tokens=1 << 20)
    with torch.inference_mode(), swap.layerwise(prefix, group_layers=2, max_new_tokens=3) as cache:
        with pytest.raises(RuntimeError, match="incomplete"), cache.step(1):
            pass
        with pytest.raises(RuntimeError, match="failed"), cache.step(1):
            pytest.fail("failed request")
        assert cache.stats()["h2d_copies"] == 1


@pytest.mark.gpu
def test_kv_close_and_late_failure(swap, monkeypatch):
    prefix = packed()
    cache = swap.layerwise(prefix, group_layers=2, max_new_tokens=3)
    copy = torch.Tensor.copy_
    calls = []

    def fail_after_copy(self, src, **kwargs):
        calls.append(self.device)
        copy(self, src, **kwargs)
        raise RuntimeError("late copy failure")

    with torch.inference_mode(), monkeypatch.context() as m:
        m.setattr(torch.Tensor, "copy_", fail_after_copy)
        with pytest.raises(RuntimeError, match="late copy failure"), cache.step(1):
            pytest.fail("submission failed")
    assert calls == [swap.owner.device]
    swap.owner.close()
    assert cache.stats()["closed"]
    cache.close()


@pytest.mark.gpu
@pytest.mark.parametrize("failure", ["order", "shape", "stream", "closed"])
def test_kv_rejects_midstep_changes(swap, failure):
    with torch.inference_mode(), swap.layerwise(packed(), group_layers=2, max_new_tokens=4) as cache:
        k, v = torch.randn(2, 2, 1, 8, dtype=torch.bfloat16, device=swap.owner.device)
        with pytest.raises(RuntimeError, match="incomplete"), cache.step(1):
            with pytest.raises(RuntimeError, match="active"), cache.step(1):
                pytest.fail("nested KV step")
            cache.update(0, k, v)
            if failure == "order":
                with pytest.raises(ValueError, match="order"):
                    cache.update(0, k, v)
            elif failure == "shape":
                with pytest.raises(ValueError, match="matching"):
                    cache.update(1, k, v[:, :, :4])
            elif failure == "stream":
                with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
                    cache.update(1, k, v)
            else:
                cache.close()
            with pytest.raises(RuntimeError, match="active KV"):
                cache.update(1, k, v)
        assert cache.stats()["steps"] == 0


@pytest.mark.gpu
def test_kv_nonzero_offset_and_pinned_budget_counts_backing(swap):
    prefix = packed()
    view = prefix[2:6]
    total = prefix.nbytes + view.nbytes // view.size(1)
    with pytest.raises(MemoryBudgetError):
        swap.layerwise(view, max_new_tokens=1, max_pinned_bytes=total - 1)
    with torch.inference_mode(), swap.layerwise(view, max_new_tokens=1, max_pinned_bytes=total) as cache:
        new = torch.randn(2, 1, 8, device=swap.owner.device, dtype=prefix.dtype)
        with cache.step(1):
            a, b = cache.update(0, new, new)
            cache.update(1, new, new)
        assert torch.equal(a[:, :-1].cpu(), view[0].transpose(0, 1))
        assert torch.equal(b[:, :-1].cpu(), view[1].transpose(0, 1))
        assert cache.stats()["pinned_bytes"] == total


@pytest.mark.gpu
def test_kv_rejects_short_update_storage(swap):
    with torch.inference_mode(), swap.layerwise(packed(), max_new_tokens=1) as cache:
        bad = torch.empty(2, 1, 8, dtype=swap.dtype, device=swap.owner.device)
        bad.untyped_storage().resize_(bad.nbytes - 1)
        with pytest.raises(ValueError, match="exceeds its storage"), cache.step(1):
            cache.update(0, bad, bad)
        assert cache.stats()["h2d_copies"] == 1
        assert cache.stats()["d2h_copies"] == 0
