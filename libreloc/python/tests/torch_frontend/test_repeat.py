"""Tiled reads from one compact H2D backing."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.window_artifact import admit_placement


def tiled(x):
    return x.repeat(5, 4, 2).to("cuda:0")


def recipe(fn, x):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    assert not report.exclusions
    candidate, = report.candidates
    return candidate.recipe


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_tile_maps(compiler, dtype):
    x = torch.arange(6, dtype=dtype).reshape(2, 3)
    r = recipe(tiled, x)
    assert r == recipe(lambda x: x.repeat(repeats=(5, 4, 2)).to("cuda:0"), x)
    assert r == recipe(lambda x: torch.ops.aten.repeat.default(x, [5, 4, 2]).to("cuda:0"), x)
    assert "reloc.repeat %x factors [5, 4, 2]" in emit_mlir(r)
    a = compiler.compile(r)
    assert a.tiles == (5, 4, 2, 2, 3)
    assert a.reads == (0, 0, 3, 0, 1)
    assert a.writes == (48, 12, 6, 3, 1)
    dense = x.as_strided(a.tiles, a.reads).clone(memory_format=torch.contiguous_format)
    torch.testing.assert_close(dense.view(r.shape), x.repeat(5, 4, 2), check_stride=True)


@pytest.mark.gpu
@pytest.mark.parametrize("shape,factors", [
    ((2, 3), (5, 4, 2)),
    ((2, 3), (1, 1)),
    ((2, 1, 3), (2, 1, 5, 3)),
    ((), (3, 2)),
])
def test_compiled_fresh_results(cuda_device, shape, factors):
    def fn(x):
        return x.repeat(factors).to("cuda:0")

    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(shape, dtype=torch.float16, pin_memory=True)
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            ref = fn(x)
            first = run(x)
            x.add_(2)
            second = run(x)
            assert first.untyped_storage() is not second.untyped_storage()
            assert first.storage_offset() == 0 and first.stride() == ref.stride()
            torch.testing.assert_close(first, ref, rtol=0, atol=0, check_stride=True)
            first.zero_()
            torch.testing.assert_close(second, fn(x), rtol=0, atol=0, check_stride=True)
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["repeat_payload_bytes"] == 2 * x.nbytes
            assert stats["repeat_transfers"] == stats["native_executions"] == 2
            assert not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_retained_host_and_live_guard(cuda_device):
    def fn(x):
        y = x.repeat(2, 3)
        return y, y.to("cuda:0"), y.to("cuda:0")

    backend = RelocBackend()
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            run = backend(torch.fx.symbolic_trace(fn), (x,))
            host, a, b = run(x)
            assert host.untyped_storage() is not x.untyped_storage()
            assert a.untyped_storage() is not b.untyped_storage()
            assert a._base is None
            host.fill_(99)
            a[0].zero_()
            torch.testing.assert_close(a[2].cpu(), x[0].repeat(3))
            torch.testing.assert_close(b.cpu(), x.repeat(2, 3))
            changed = x.t()
            torch.testing.assert_close(run(changed), fn(changed), check_stride=True)
            assert backend.stats()["repeat_transfers"] == 2
            assert backend.stats()["fallbacks"] == {"repeat_source": 1}
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_plan(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected tile map")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(2, 3)
        gm = torch.fx.symbolic_trace(tiled)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), tiled(x), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.parametrize("field,bad", [
    ("tiles", [5, 2, 4, 2, 3]),
    ("reads", [0, 0, 3, 1, 0]),
    ("writes", [0, 12, 6, 3, 1]),
    ("shape", [5, 6, 8]),
    ("reads", [0, 0, 3, 0, True]),
])
def test_forged_map(compiler, field, bad):
    r = recipe(tiled, torch.randn(2, 3))
    a = compiler.compile(r)
    manifest = dict(a.manifest, broadcast={**a.manifest["broadcast"], field: bad})
    with pytest.raises(UnsupportedRecipe, match="broadcast map"):
        admit_placement(r, emit_mlir(r).encode(), a.plan, manifest)


def mutate(x):
    y = x.repeat(2, 3)
    y.add_(3)
    return y.to("cuda:0")


@pytest.mark.parametrize("fn,x,reason", [
    (lambda x: x.repeat(0, 3).to("cuda:0"), torch.ones(2, 3), "empty_tensor"),
    (tiled, torch.empty(0, 3), "empty_tensor"),
    (lambda x: x.repeat(-1, 3).to("cuda:0"), torch.ones(2, 3), "repeat_factor"),
    (lambda x: x.repeat(3).to("cuda:0"), torch.ones(2, 3), "repeat_rank"),
    (lambda x: x.repeat(1 << 60, 1).to("cuda:0"), torch.ones(2, 3), "integer_overflow"),
    (lambda x: x.repeat(1 << 62, 1).to("cuda:0"), torch.ones(2, 3), "integer_overflow"),
    (lambda x: x.repeat(x.size(0), 3).to("cuda:0"), torch.ones(2, 3), "symbolic_repeat"),
    (tiled, torch.randn(3, 2).t(), "source_layout"),
    (tiled, torch.randn(3, 3)[1:], "source_layout"),
    (mutate, torch.ones(2, 3), "mutation"),
    (lambda x: x.repeat(2, 3).to("cuda:0", non_blocking=True), torch.ones(2, 3),
     "nonblocking_unavailable"),
    (lambda x: x.repeat(2, 3).to("cuda:0", dtype=torch.float16), torch.ones(2, 3),
     "repeat_destination"),
])
def test_exclusions(fn, x, reason):
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(fn)
        assert backend(gm, (x,)).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


def test_dynamic_extent_keeps_original():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    fake = mode.from_tensor(torch.randn(2, 3), static_shapes=False)
    report = import_graph(torch.fx.symbolic_trace(tiled), (fake,))
    assert not report.candidates
    assert "symbolic_repeat" in {e.reason for e in report.exclusions}


@pytest.mark.parametrize("factors", [(0, 3), (1, 1), (2, 3)])
def test_host_only_stays_fresh(factors):
    x = torch.randn(2, 3)
    gm = torch.fx.symbolic_trace(lambda x: x.repeat(factors))
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        out = run(x)
        assert out.untyped_storage() is not x.untyped_storage()
        torch.testing.assert_close(out, x.repeat(factors), check_stride=True)
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("shape,factors,reason", [
    ((3, 2), (2, 4), "source_layout"),
    ((3, 2), (0, 4), "empty_tensor"),
    ((0, 2), (2, 4), "empty_tensor"),
])
def test_original_transfer_for_unsupported_inputs(cuda_device, shape, factors, reason):
    def fn(x):
        return x.repeat(factors).to("cuda:0")

    x = torch.randn(shape)
    if reason == "source_layout":
        x = x.t()
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(fn)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), fn(x), check_stride=True)
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()
