"""Repeated host reads and independent dense device writes."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import BroadcastRecipe
from reloc_torch.window_artifact import admit_placement


def expand(x):
    return x.expand(5, -1, 4, -1).to("cuda:0")


def witness(x, other):
    return x.expand_as(other).to("cuda:0")


def recipe(fn, *args):
    report = import_graph(torch.fx.symbolic_trace(fn), args)
    assert not report.exclusions
    candidate, = report.candidates
    assert isinstance(candidate.recipe, BroadcastRecipe)
    return candidate.recipe


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_compiled_maps(compiler, dtype):
    x = torch.randn(2, 1, 3, dtype=dtype)
    shape = (5, 2, 4, 3)
    r = recipe(expand, x)
    assert r == recipe(witness, x, torch.empty(shape))
    assert r == recipe(lambda x: torch.broadcast_to(input=x, size=shape).to("cuda:0"), x)
    assert r == recipe(lambda x: x.broadcast_to(shape).to("cuda:0"), x)
    assert r == recipe(lambda x: torch.ops.aten.expand.default(x, shape).to("cuda:0"), x)
    assert "reloc.broadcast %x" in emit_mlir(r)
    a = compiler.compile(r)
    assert a.manifest["plan_count"] == 1
    assert a.reads == (0, 3, 0, 1)
    assert a.writes == (24, 12, 3, 1)
    actual = x.as_strided(shape, a.reads).clone(memory_format=torch.contiguous_format)
    torch.testing.assert_close(actual, x.expand(shape).contiguous(), check_stride=True)


@pytest.mark.parametrize("field,bad", [("reads", [3, 1]), ("writes", [0, 1]),
                                        ("writes", [3, True]), ("shape", [2, 3])])
def test_forged_mapping(compiler, field, bad):
    r = recipe(lambda x: x.expand(4, -1).to("cuda:0"), torch.ones(1, 3))
    a = compiler.compile(r)
    manifest = dict(a.manifest, broadcast={**a.manifest["broadcast"], field: bad})
    with pytest.raises(UnsupportedRecipe, match="broadcast map"):
        admit_placement(r, emit_mlir(r).encode(), a.plan, manifest)


@pytest.mark.gpu
@pytest.mark.parametrize("fn,shape", [
    (expand, (2, 1, 3)),
    (lambda x: torch.broadcast_to(x, (2, 4, 3)).to("cuda:0"), ()),
    (lambda x: x.expand(1, 4, 1, 3).to("cuda:0"), (1, 3)),
])
def test_fullgraph_transfer(cuda_device, fn, shape):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(shape, dtype=torch.bfloat16, pin_memory=True)
            run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            expected = fn(x)
            first = run(x)
            x.add_(1)
            second = run(x)
            assert first.untyped_storage() is not second.untyped_storage()
            assert first.stride() == expected.stride()
            torch.testing.assert_close(first, expected, rtol=0, atol=0, check_stride=True)
            torch.testing.assert_close(second, fn(x), rtol=0, atol=0, check_stride=True)
            stats = backend.stats()
            assert stats["broadcast_payload_bytes"] == 2 * x.nbytes
            assert stats["broadcast_transfers"] == stats["folded_executions"] == 2
            assert not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_cpu_alias_and_witness_guard(cuda_device):
    def escaped(x, other):
        view = x.expand_as(other)
        return view, view.to("cuda:0")

    backend = RelocBackend()
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x, y = torch.randn(1, 3), torch.empty(4, 3)
            run = backend(torch.fx.symbolic_trace(escaped), (x, y))
            view, out = run(x, y)
            assert view.stride() == (0, 1)
            assert view.untyped_storage() is x.untyped_storage()
            out[0].zero_()
            torch.testing.assert_close(out[1].cpu(), x[0])
            for source, target in ((x, y[:2]), (torch.randn(4, 1), y)):
                torch.testing.assert_close(run(source, target), escaped(source, target), check_stride=True)
            assert backend.stats()["broadcast_transfers"] == 1
            assert backend.stats()["fallbacks"] == {"broadcast_witness": 1, "broadcast_source": 1}
    finally:
        backend.close()


def mutate(x):
    view = x.expand(4, 3)
    view[0].zero_()
    return view.to("cuda:0")


@pytest.mark.parametrize("fn,x,reason", [
    (lambda x: x.expand(-1, 2, 3).to("cuda:0"), torch.ones(1, 3), "broadcast_shape"),
    (lambda x: x.expand(4, 3).to("cuda:0"), torch.ones(2, 3), "broadcast_shape"),
    (lambda x: x.expand(3).to("cuda:0"), torch.ones(1, 3), "broadcast_rank"),
    (lambda x: x.expand(0, 3).to("cuda:0"), torch.ones(1, 3), "empty_tensor"),
    (lambda x: x.expand(2, -1).to("cuda:0"), torch.ones(1, 0), "empty_tensor"),
    (lambda x: x.expand(1 << 62, 3).to("cuda:0"), torch.ones(1, 3), "integer_overflow"),
    (lambda x: x.expand(1).to("cuda:0"), torch.ones(()), "broadcast_identity"),
    (lambda x: x.expand(4, 3).to("cuda:0"), torch.ones(1, 6)[:, ::2], "source_layout"),
    (lambda x: x.expand(4, 3).to("cuda:0"), torch.ones(2, 3)[1:], "source_layout"),
    (lambda x: x.expand(4, 3).to("cuda:0", non_blocking=True), torch.ones(1, 3),
     "nonblocking_unavailable"),
    (lambda x: x.expand(4, 3).to("cuda:0", dtype=torch.float16), torch.ones(1, 3),
     "broadcast_destination"),
    (mutate, torch.ones(1, 3), "mutation"),
])
def test_exclusions(fn, x, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        assert backend(gm, (x,)).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


def test_view_only():
    x = torch.ones(1, 3)
    gm = torch.fx.symbolic_trace(lambda x: x.expand(4, -1))
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        y = run(x)
        assert y.stride() == (0, 1)
        x.zero_()
        assert not y.any()
    finally:
        backend.close()


@pytest.mark.gpu
def test_compiler_rejection(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected broadcast")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(2, 1, 3)
        gm = torch.fx.symbolic_trace(expand)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), expand(x), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


def test_dynamic_extent_keeps_original():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    fake = mode.from_tensor(torch.randn(2, 1, 3), static_shapes=False)
    report = import_graph(torch.fx.symbolic_trace(expand), (fake,))
    assert not report.candidates
    assert "symbolic_broadcast" in {e.reason for e in report.exclusions}
