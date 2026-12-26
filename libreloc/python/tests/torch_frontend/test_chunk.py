"""Chunk arity, shared views and selected copies through the split compiler."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import SplitRecipe


def selected(x):
    pieces = torch.chunk(x, 6, dim=-2)
    return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0")


def recipe(fn, x):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    assert not report.exclusions
    candidate, = report.candidates
    assert isinstance(candidate.recipe, SplitRecipe)
    return candidate.recipe


@pytest.mark.parametrize("length,count", [(12, 6), (11, 6), (13, 6), (7, 6),
                                           (3, 8), (1, 9), (7, 1)])
def test_actual_arity_and_order(compiler, length, count):
    def fn(x):
        parts = x.chunk(chunks=count, dim=-2)
        return parts[-1].to("cuda:0"), parts[0].to("cuda:0")

    x = torch.arange(2 * length * 4, dtype=torch.float32).reshape(2, length, 4)
    expected = torch.chunk(x, count, dim=1)
    r = recipe(fn, x)
    assert r.axis == 1 and r.sizes == tuple(t.size(1) for t in expected)
    assert r.pieces == (len(expected) - 1, 0)
    assert "reloc.split %x axis 1" in emit_mlir(r)
    window = compiler.compile(r).window
    assert len(window.manifest["inputs"]) == 1
    assert [s["base"] for s in window.manifest["results"]] == [expected[-1].storage_offset(), 0]
    refs = [expected[-1], expected[0]]
    outputs = [torch.empty(t.shape) for t in refs]
    window.execute([x.numpy()], [t.numpy() for t in outputs])
    torch.testing.assert_close(outputs, refs, rtol=0, atol=0)


def test_normalizes_spelling_and_reuses_partition():
    x = torch.randn(2, 7, 4)

    def named(x):
        p = torch.chunk(input=x, chunks=6, axis=1)
        return p[3].to("cuda:0"), p[0].to("cuda:0")

    def aten(x):
        p = torch.ops.aten.chunk.default(x, 6, 1)
        return p[-1].to("cuda:0"), p[0].to("cuda:0")

    def split(x):
        p = x.split(2, 1)
        return p[3].to("cuda:0"), p[0].to("cuda:0")

    assert recipe(selected, x) == recipe(named, x) == recipe(aten, x) == recipe(split, x)


def escape(x):
    parts = x.chunk(6, 1)
    return parts, parts[0].to("cuda:0")


def mutate(x):
    parts = x.chunk(6, 1)
    first = parts[0].to("cuda:0")
    parts[-1].zero_()
    return first


@pytest.mark.parametrize("fn,length,reason", [
    (selected, 0, "chunk_empty"),
    (lambda x: x.chunk(0, 1)[0].to("cuda:0"), 7, "chunk_count"),
    (lambda x: x.chunk(2**63 - 1, 1)[0].to("cuda:0"), 7, "chunk_count"),
    (lambda x: x.chunk(-2, 1)[0].to("cuda:0"), 7, "chunk_count"),
    (lambda x: x.chunk(x.size(0), 1)[0].to("cuda:0"), 7, "symbolic_chunk"),
    (lambda x: x.chunk(6, 1)[4].to("cuda:0"), 7, "split_tuple_use"),
    (escape, 7, "split_tuple_use"),
    (mutate, 7, "mutation"),
])
def test_retained_graph(fn, length, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        assert backend(gm, (torch.randn(2, length, 4),)).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


def test_symbolic_extent_does_not_specialize_to_hint():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    fake = mode.from_tensor(torch.randn(2, 7, 4), static_shapes=False)
    report = import_graph(torch.fx.symbolic_trace(selected), (fake,))
    assert not report.candidates
    assert "symbolic_chunk" in {e.reason for e in report.exclusions}


def test_inconsistent_captured_tuple_is_retained():
    x = torch.randn(2, 7, 4)
    gm = torch.fx.symbolic_trace(selected)
    chunk = next(n for n in gm.graph.nodes if n.target is torch.chunk)
    chunk.meta["example_value"] = torch.chunk(x, 3, 1)
    report = import_graph(gm, (x,))
    assert not report.candidates
    assert "chunk_arity" in {e.reason for e in report.exclusions}


@pytest.mark.gpu
def test_live_length_change_replays_original_chunk(cuda_device):
    backend = RelocBackend()
    try:
        x = torch.randn(2, 7, 4)
        run = backend(torch.fx.symbolic_trace(selected), (x,))
        for length in (7, 13, 2, 0, 7):
            value = torch.randn(2, length, 4)
            torch.testing.assert_close(run(value), selected(value), check_stride=True, rtol=0, atol=0)
        stats = backend.stats()
        assert stats["folded_executions"] == 2
        assert stats["fallbacks"] == {"split_source": 2, "empty_tensor": 1}
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("length", [7, 3, 1])
def test_fullgraph_views_and_copies(cuda_device, length):
    def fn(x):
        p = x.chunk(6, dim=1)
        a = p[-1].to("cuda:0")
        return p[-1], a, a, p[0].to("cuda:0")

    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(2, length, 4, dtype=torch.float16)
            run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            outputs = run(x)
            torch.testing.assert_close(outputs, fn(x), rtol=0, atol=0, check_stride=True)
            view, a, again, b = outputs
            assert view.data_ptr() == x.chunk(6, 1)[-1].data_ptr()
            assert a is again and a.data_ptr() != b.data_ptr()
            expected = b.clone()
            view.zero_()
            assert not x.chunk(6, 1)[-1].count_nonzero()
            a.zero_()
            torch.testing.assert_close(b, expected)
        stats = backend.stats()
        assert stats["folded_executions"] == 1 and not stats["fallbacks"]
        assert stats["split_transfers"] == 2
        assert stats["split_payload_bytes"] == a.nbytes + b.nbytes
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact_runs_original(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected split")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(2, 7, 4)
        gm = torch.fx.symbolic_trace(selected)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), selected(x), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_dynamic_capture_keeps_actual_view_tuple(cuda_device):
    def fn(x):
        parts = x.chunk(6, 1)
        return parts, parts[-1].to("cuda:0")

    backend = RelocBackend()
    try:
        with torch.inference_mode():
            run = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
            for length, count in [(7, 4), (13, 5), (3, 3), (0, 6), (7, 4)]:
                x = torch.randn(2, length, 4)
                parts, copied = run(x)
                assert len(parts) == count
                torch.testing.assert_close((parts, copied), fn(x), check_stride=True)
                assert all(p.untyped_storage() is x.untyped_storage() for p in parts)
        assert "symbolic_chunk" in backend.stats()["exclusions"]
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()
