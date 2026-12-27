"""Compiler-backed aliases and independent transfers for torch.unbind."""
import gc

import pytest
import torch

import pyreloc
from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import SplitRecipe, UnbindRecipe
from reloc_torch.transport import _storage_view
from reloc_torch.window_artifact import admit_placement


def packed(x):
    return x.to("cuda:0").transpose(1, 2).unbind(0)


def partial(x):
    views = torch.unbind(x.to("cuda:0"), dim=-2)
    return views[-1], views[0], views[-1]


def copies(x):
    views = x.unbind(1)
    return views[-1].to("cuda:0"), views[0].to("cuda:0"), views[0].to("cuda:0")


def recipe(fn, x):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    assert not report.exclusions
    candidate, = report.candidates
    return candidate.recipe


def host(x):
    return _storage_view(x, "host", -1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layers", [1, 3, 72])
def test_one_backing_and_ordered_kv_maps(compiler, dtype, layers):
    x = torch.randn(layers, 7, 2, 4, dtype=dtype)
    r = recipe(packed, x)
    assert isinstance(r, UnbindRecipe)
    assert "reloc.unbind %x order [0, 2, 1, 3] axis 0" in emit_mlir(r)
    a = compiler.compile(r)
    assert a.manifest["plan_count"] == 1
    assert a.strides == (4, 8, 1)
    assert a.offsets == tuple(range(0, x.numel(), x.stride(0)))
    backing = torch.empty_like(x)
    a.layout.execute([host(x)], host(backing), 0, (x, backing))
    actual = tuple(backing.as_strided((2, 7, 4), a.strides, offset) for offset in a.offsets)
    torch.testing.assert_close(actual, x.transpose(1, 2).unbind(0), rtol=0, atol=0, check_stride=True)
    with pytest.raises(pyreloc.BindError):
        a.layout.execute([host(x)], host(x), 0, (x, x))


def test_spellings_and_inner_coordinate(compiler):
    def aten(x):
        views = torch.ops.aten.unbind.int(x.to("cuda:0"), 1)
        return views[2], views[0]

    def named(x):
        return torch.unbind(input=x.to("cuda:0"), dim=1)

    x = torch.randn(2, 3, 5)
    r = recipe(partial, x)
    assert r == recipe(aten, x) == recipe(named, x)
    a = compiler.compile(r)
    assert a.strides == (15, 1) and a.offsets == (0, 5, 10)


def test_unbind_before_transfer_folds_to_projected_windows(compiler):
    x = torch.randn(2, 3, 5)
    r = recipe(copies, x)
    assert isinstance(r, SplitRecipe) and r.drop_axis
    assert r.pieces == (2, 0, 0)
    assert "reloc.reshape %w0 to [2, 5]" in emit_mlir(r)
    window = compiler.compile(r).window
    assert [v["base"] for v in window.manifest["results"]] == [10, 0, 0]
    out = [torch.empty(2, 5) for _ in r.pieces]
    window.execute([x.numpy()], [t.numpy() for t in out])
    torch.testing.assert_close(out, [x[:, i] for i in r.pieces], rtol=0, atol=0)


@pytest.mark.parametrize("field,bad", [("offsets", [0, 0, 10]), ("strides", [5, 1]),
                                        ("axis", False), ("order", [1, 0, 2])])
def test_forged_view_map_rejected(compiler, field, bad):
    r = recipe(partial, torch.randn(2, 3, 5))
    a = compiler.compile(r)
    manifest = dict(a.manifest, views={**a.manifest["views"], field: bad})
    with pytest.raises(UnsupportedRecipe, match="unbind view map"):
        admit_placement(r, emit_mlir(r).encode(), a.plan, manifest)
    with pytest.raises(pyreloc.BindError):
        pyreloc.PlacementLayout.bind_backing(pyreloc.bind(pyreloc.load_plan(a.plan), {}), [2, 3, 6])


def mutate(x):
    views = x.to("cuda:0").unbind(1)
    views[0].zero_()
    return views[1]


@pytest.mark.parametrize("fn,x,reason", [
    (packed, torch.empty(0, 7, 2), "empty_tensor"),
    (packed, torch.empty(2, 0, 4), "empty_tensor"),
    (packed, torch.empty(2, 3, 4).transpose(0, 1), "source_layout"),
    (packed, torch.empty(3, 3, 4)[1:], "source_layout"),
    (copies, torch.empty(2, 3, 4).transpose(0, 1), "source_layout"),
    (mutate, torch.empty(2, 3, 4), "mutation"),
    (lambda x: x.to("cuda:0", non_blocking=True).unbind(0), torch.empty(3, 4),
     "nonblocking_unavailable"),
])
def test_unsupported_graph_stays_intact(fn, x, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        assert backend(gm, (x,)).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [packed, partial])
def test_fullgraph_order_lifetime_and_stream(fn, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(4, 7, 2, dtype=torch.bfloat16, pin_memory=True)
            run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            first = run(x)
            ref = fn(x)
            torch.testing.assert_close(first, ref, rtol=0, atol=0, check_stride=True)
            assert [t.storage_offset() for t in first] == [t.storage_offset() for t in ref]
            assert all(t.untyped_storage() is first[0].untyped_storage() for t in first)
            retained = first[-1]
            del first
            x.add_(1)
            second = run(x)
            assert retained.untyped_storage() is not second[0].untyped_storage()
            torch.testing.assert_close(second, fn(x), rtol=0, atol=0, check_stride=True)
            assert backend.stats()["unbind_payload_bytes"] == 2 * x.nbytes
            assert backend.stats()["unbind_transfers"] == backend.stats()["folded_executions"] == 2
            assert not backend.stats()["fallbacks"]
            del second, run, x
            backend.close()
            gc.collect()
            torch.testing.assert_close(retained, ref[-1], rtol=0, atol=0, check_stride=True)
    finally:
        backend.close()


@pytest.mark.gpu
def test_live_layer_count_and_layout_guard(cuda_device):
    backend = RelocBackend()
    try:
        x = torch.randn(3, 4, 2)
        run = backend(torch.fx.symbolic_trace(packed), (x,))
        for value in (x, torch.randn(5, 4, 2), torch.empty(0, 4, 2),
                      torch.randn(4, 3, 2).transpose(0, 1), x):
            result = run(value)
            assert isinstance(result, tuple) and len(result) == len(value)
            torch.testing.assert_close(result, packed(value), check_stride=True)
        assert backend.stats()["unbind_transfers"] == 2
        assert backend.stats()["fallbacks"] == {"unbind_source": 3}
    finally:
        backend.close()


@pytest.mark.gpu
def test_independent_copies(cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode():
            x = torch.randn(2, 3, 4)
            run = torch.compile(copies, backend=backend, fullgraph=True, dynamic=False)
            outputs = run(x)
            torch.testing.assert_close(outputs, copies(x), rtol=0, atol=0, check_stride=True)
            assert len({t.data_ptr() for t in outputs}) == 3
            outputs[1].zero_()
            torch.testing.assert_close(outputs[2].cpu(), x[:, 0])
            assert backend.stats()["split_transfers"] == 3
            assert backend.stats()["unbind_transfers"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact_runs_original(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected unbind")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(3, 4, 2)
        gm = torch.fx.symbolic_trace(packed)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), packed(x), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()
