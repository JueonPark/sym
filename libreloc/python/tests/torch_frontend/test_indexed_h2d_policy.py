"""Indexed FX scheduling controls and the native schedule that actually ran."""
from types import SimpleNamespace

import pytest
import torch

import reloc_torch as reloc


def lookup(x, ids):
    return x.index_select(0, ids).half().cuda()


@pytest.mark.parametrize("options,error", [
    (dict(mode=False), TypeError),
    (dict(mode="auto"), ValueError),
    (dict(mode="fixed"), ValueError),
    (dict(mode="fixed", chunk_size=True), TypeError),
    (dict(mode="fixed", chunk_size=1.5), TypeError),
    (dict(mode="fixed", chunk_size=0), ValueError),
    (dict(mode="fixed", chunk_size=1 << 64), ValueError),
    (dict(mode="fixed", chunk_size=8, buffers=False), TypeError),
    (dict(mode="fixed", chunk_size=8, buffers=0), ValueError),
    (dict(mode="fixed", chunk_size=8, buffers=1 << 31), ValueError),
    (dict(mode="whole", chunk_size=8), ValueError),
    (dict(mode="whole", buffers=2), ValueError),
])
def test_invalid_schedule(options, error):
    with pytest.raises(error):
        reloc.IndexedH2DPolicy(**options)


def test_conflicting_owners_and_buffers(counting_runtime):
    policy = reloc.IndexedH2DPolicy(mode="fixed", chunk_size=1024, buffers=1)
    with pytest.raises(TypeError, match="indexed_h2d"):
        reloc.RelocBackend(indexed_h2d="whole")
    with pytest.raises(ValueError, match="custom runtime"):
        reloc.RelocBackend(runtime=counting_runtime, indexed_h2d=policy)
    with pytest.raises(ValueError, match="n_buffers"):
        reloc.RelocBackend(transfer_options={"n_buffers": 2}, indexed_h2d=policy)


@pytest.mark.parametrize("mode", ["fixed", "whole"])
def test_options_only_reach_indexed_dispatch(monkeypatch, mode):
    policy = (reloc.IndexedH2DPolicy(mode, chunk_size=777) if mode == "fixed"
              else reloc.IndexedH2DPolicy(mode))
    shared = dict(n_buffers=1, gather_threads=2, pinning="pageable")
    backend = reloc.RelocBackend(indexed_h2d=policy, transfer_options=shared, transfer_resources=None)
    seen = []

    def capture(request, *, resources, **options):
        seen.append(options)
        return SimpleNamespace(tensor=None, report={})

    try:
        adapter = backend.runtime
        monkeypatch.setattr(adapter, "_dispatch", lambda: SimpleNamespace(execute_typed_transfer=capture))
        monkeypatch.setattr(adapter._module, "execute_transfer", capture)
        for typed, indexed in [(True, True), (True, False), (False, False)]:
            request = SimpleNamespace(index=object() if indexed else None)
            adapter.execute(SimpleNamespace(compiled=SimpleNamespace(typed=typed), request=request))
        override = dict(chunk_size=777) if mode == "fixed" else dict(pipeline=False)
        assert seen == [shared | override, shared, shared]
        assert backend.stats()["indexed_h2d"]["executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("mode", ["legacy", "fixed", "whole"])
@torch.inference_mode()
def test_compiled_indexed_schedule(cuda_device, mode, prepared):
    # 200 wire bytes per row. The 701-byte target allows three whole rows.
    policy = None
    if mode == "fixed":
        policy = reloc.IndexedH2DPolicy(mode, chunk_size=701, buffers=1)
    if mode == "whole":
        policy = reloc.IndexedH2DPolicy(mode)
    preparation = reloc.PreparedExecutionPolicy(min_bytes=0, min_reuses=0) if prepared else False
    backend = reloc.RelocBackend(compute_backend="inductor", indexed_h2d=policy,
                                 prepared_execution=preparation)
    try:
        run = torch.compile(lookup, backend=backend, dynamic=True, fullgraph=True)
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(37, 100)
            held = []
            for rows in (8, 11, 2):
                ids = torch.arange(rows) % 5
                for delta in (0, 3):
                    ids.add_(delta)
                    x.add_(1)
                    out = run(x, ids)
                    expected = lookup(x, ids)
                    held.append((out, expected))
                    snapshot = backend.stats()["indexed_h2d"]
                    last = snapshot["last"]
                    assert snapshot["executions"] == len(held)
                    assert last["mode"] == mode
                    assert last["chunk_size"] == (701 if mode == "fixed" else None)
                    assert last["buffers"] == (1 if mode == "fixed" else None)
                    chunks = (rows + 2) // 3 if mode == "fixed" else 1
                    pipeline = ("whole_disabled" if mode == "whole" else
                                "chunked" if chunks > 1 else "whole_single_chunk")
                    assert last["host_pipeline"] == pipeline
                    assert last["host_chunks"] == chunks
                    assert last["host_buffers"] == 1
                    assert last["host_chunk_bytes"] == 200 * (3 if chunks > 1 else rows)
                    last.clear()  # snapshots must not mutate the next read
                    assert backend.stats()["indexed_h2d"]["last"]["mode"] == mode
            for out, expected in held:
                assert out.stride() == expected.stride()
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        stats = backend.stats()
        assert stats["indexed_h2d"]["chunks"] == (16 if mode == "fixed" else 6)
        assert stats["native_executions"] == stats["typed_executions"] == len(held)
        assert stats["dispatches"] == {"cpu_reference": len(held)}
        assert stats["typed_payload_bytes"] == 2 * (8 + 11 + 2) * 200
        assert not stats["fallbacks"]
        if prepared:
            assert stats["prepared_execution"]["index_bindings"] == len(held)
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("mode,chunks", [("legacy", 24), ("fixed", 3), ("whole", 1)])
def test_graphsage_batch_zero_geometry(cuda_device, mode, chunks):
    # Match the feature wire shape in #425 without requiring the dataset.
    policy = {"legacy": None, "fixed": reloc.IndexedH2DPolicy("fixed", 8 << 20, buffers=2),
              "whole": reloc.IndexedH2DPolicy("whole")}[mode]
    backend = reloc.RelocBackend(indexed_h2d=policy)
    try:
        x, ids = torch.randn(311, 100), torch.arange(122177) % 311
        run = backend(torch.fx.symbolic_trace(lookup), (x, ids))
        assert torch.equal(run(x, ids), lookup(x, ids))
        stats = backend.stats()
        assert stats["typed_payload_bytes"] == 24_435_400
        assert stats["indexed_h2d"]["last"]["host_chunks"] == chunks
        assert not stats["fallbacks"]
        ids[0] = -1
        with pytest.raises((IndexError, RuntimeError), match="out of|bounds"):
            run(x, ids)
        assert backend.stats()["indexed_h2d"] == stats["indexed_h2d"]
        assert backend.stats()["fallbacks"] == {"index_out_of_range": 1}
    finally:
        backend.close()


@pytest.mark.gpu
def test_whole_respects_live_limit(cuda_device):
    with reloc.TransferResources(max_typed_live_bytes=512) as resources:
        backend = reloc.RelocBackend(indexed_h2d=reloc.IndexedH2DPolicy("whole"),
                                     transfer_resources=resources)
        try:
            x, ids = torch.randn(11, 100), torch.arange(8)
            run = backend(torch.fx.symbolic_trace(lookup), (x, ids))
            with pytest.raises(RuntimeError, match="live-byte limit"):
                run(x, ids)
            assert not backend.stats()["fallbacks"]
            assert backend.stats()["indexed_h2d"]["executions"] == 0
        finally:
            backend.close()
