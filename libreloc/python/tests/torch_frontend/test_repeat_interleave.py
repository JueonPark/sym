"""Fixed consecutive reads at a blocking H2D boundary."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.window_artifact import admit_placement


def middle(x):
    return torch.repeat_interleave(x, 4, dim=-2, output_size=12).to("cuda:0")


def flat(x):
    return x.repeat_interleave(3).to("cuda:0")


def recipe(fn, x):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    assert not report.exclusions
    candidate, = report.candidates
    return candidate.recipe


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_dimension_map(compiler, dtype):
    x = torch.arange(30, dtype=dtype).reshape(2, 3, 5)
    r = recipe(middle, x)
    assert r == recipe(lambda x: x.repeat_interleave(repeats=4, axis=1).to("cuda:0"), x)
    assert r == recipe(lambda x: torch.ops.aten.repeat_interleave.self_int(x, 4, 1).to("cuda:0"), x)
    assert "reloc.repeat_interleave %x count 4 axis 1" in emit_mlir(r)
    a = compiler.compile(r)
    assert a.tiles == (2, 3, 4, 5)
    assert a.reads == (15, 5, 0, 1)
    assert a.writes == (60, 20, 5, 1)
    out = x.as_strided(a.tiles, a.reads).contiguous().view(r.shape)
    torch.testing.assert_close(out, x.repeat_interleave(4, dim=1), check_stride=True)


def test_flatten(compiler):
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    r = recipe(flat, x)
    assert r == recipe(lambda x: torch.repeat_interleave(input=x, repeats=3, output_size=18).to("cuda:0"), x)
    assert "reloc.repeat_interleave %x count 3 :" in emit_mlir(r)
    a = compiler.compile(r)
    assert a.tiles == (6, 3) and a.reads == (1, 0) and a.writes == (3, 1)
    out = x.as_strided(a.tiles, a.reads).contiguous().view(r.shape)
    torch.testing.assert_close(out, x.repeat_interleave(3), check_stride=True)


@pytest.mark.parametrize("field,bad", [
    ("tiles", [2, 4, 3, 5]),
    ("reads", [15, 0, 5, 1]),
    ("writes", [60, 20, 0, 1]),
    ("shape", [2, 3, 20]),
])
def test_reject_wrong_mapping(compiler, field, bad):
    r = recipe(middle, torch.randn(2, 3, 5))
    a = compiler.compile(r)
    manifest = dict(a.manifest, broadcast={**a.manifest["broadcast"], field: bad})
    with pytest.raises(UnsupportedRecipe, match="broadcast map"):
        admit_placement(r, emit_mlir(r).encode(), a.plan, manifest)


def variable(x, repeats):
    return torch.repeat_interleave(x, repeats, dim=0).to("cuda:0")


def mutate(x):
    y = x.repeat_interleave(2, dim=1)
    y.add_(1)
    return y.to("cuda:0")


@pytest.mark.parametrize("fn,inputs,reason", [
    (lambda x: x.repeat_interleave(0, 1).to("cuda:0"), (torch.ones(2, 3),), "empty_tensor"),
    (flat, (torch.empty(2, 0),), "empty_tensor"),
    (lambda x: x.repeat_interleave(-1).to("cuda:0"), (torch.ones(2),), "interleave_count"),
    (lambda x: x.repeat_interleave(2, -3).to("cuda:0"), (torch.ones(2, 3),), "interleave_axis"),
    (lambda x: x.repeat_interleave(2, 0).to("cuda:0"), (torch.ones(()),), "interleave_axis"),
    (lambda x: x.repeat_interleave(2, 1, output_size=12).to("cuda:0"),
     (torch.ones(2, 3),), "interleave_output_size"),
    (lambda x: x.repeat_interleave(2, output_size=6).to("cuda:0"),
     (torch.ones(2, 3),), "interleave_output_size"),
    (lambda x: x.repeat_interleave(1 << 60, 1).to("cuda:0"), (torch.ones(2, 3),), "integer_overflow"),
    (variable, (torch.ones(2, 3), torch.tensor([1, 2])), "interleave_tensor"),
    (variable, (torch.ones(2, 3), torch.tensor(2)), "interleave_tensor"),
    (variable, (torch.ones(2, 3), 2), "symbolic_interleave"),
    (lambda x: x.repeat_interleave(x.size(0)).to("cuda:0"), (torch.ones(2, 3),), "symbolic_interleave"),
    (flat, (torch.ones(2, 3).t(),), "source_layout"),
    (mutate, (torch.ones(2, 3),), "mutation"),
    (lambda x: x.repeat_interleave(2).to("cuda:0", non_blocking=True),
     (torch.ones(2, 3),), "nonblocking_unavailable"),
])
def test_exclusions(fn, inputs, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        assert backend(gm, inputs).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


def test_dynamic_extent():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    fake = mode.from_tensor(torch.randn(2, 3, 5), static_shapes=False)
    report = import_graph(torch.fx.symbolic_trace(middle), (fake,))
    assert not report.candidates
    assert "symbolic_interleave" in {e.reason for e in report.exclusions}


@pytest.mark.gpu
@pytest.mark.parametrize("fn,shape", [
    (middle, (2, 3, 5)), (flat, (2, 3)), (flat, ()),
    (lambda x: x.repeat_interleave(1, dim=0).to("cuda:0"), (2, 3)),
    (lambda x: x.repeat_interleave(5, dim=-1).to("cuda:0"), (2, 3)),
])
def test_fullgraph_transfer(cuda_device, fn, shape):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(shape, dtype=torch.float16, pin_memory=True)
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            expected = fn(x)
            first = run(x)
            x.add_(2)
            second = run(x)
            assert first.untyped_storage() is not second.untyped_storage()
            assert first.storage_offset() == 0 and first.stride() == expected.stride()
            torch.testing.assert_close(first, expected, rtol=0, atol=0, check_stride=True)
            first.zero_()
            torch.testing.assert_close(second, fn(x), rtol=0, atol=0, check_stride=True)
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["interleave_payload_bytes"] == 2 * x.nbytes
            assert stats["interleave_transfers"] == stats["native_executions"] == 2
            assert not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.parametrize("repeats", [torch.tensor([1, 2]), torch.tensor(2), 2])
@pytest.mark.gpu
def test_live_counts_run_original(cuda_device, repeats):
    x = torch.randn(2, 3)
    gm = torch.fx.symbolic_trace(variable)
    backend = RelocBackend()
    try:
        run = backend(gm, (x, repeats))
        assert run.rewritten is gm
        for count in (repeats, 0 * repeats, repeats + 1):
            torch.testing.assert_close(run(x, count), variable(x, count), check_stride=True)
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


def test_invalid_output_size_raises():
    def bad(x):
        return x.repeat_interleave(2, dim=0, output_size=5).to("cuda:0")

    x = torch.randn(2, 3)
    gm = torch.fx.symbolic_trace(bad)
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        with pytest.raises(RuntimeError, match="Invalid output_size"):
            run(x)
    finally:
        backend.close()


@pytest.mark.gpu
def test_host_result_and_shape_guard(cuda_device):
    def escaped(x):
        y = x.repeat_interleave(3, dim=-1)
        return y, y.to("cuda:0")

    x = torch.randn(2, 3)
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(escaped), (x,))
        host, device = run(x)
        assert host.untyped_storage() is not x.untyped_storage()
        host.zero_()
        torch.testing.assert_close(device.cpu(), x.repeat_interleave(3, dim=-1))
        changed = x[:1]
        torch.testing.assert_close(run(changed), escaped(changed), check_stride=True)
        assert backend.stats()["interleave_transfers"] == 1
        assert backend.stats()["fallbacks"] == {"interleave_source": 1}
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_plan(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected consecutive reads")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(2, 3, 5)
        gm = torch.fx.symbolic_trace(middle)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), middle(x), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_cuda_only_interleave_is_not_a_transfer(cuda_device):
    def positional(x):
        return x.sin().repeat_interleave(3, dim=0, output_size=3)

    backend = RelocBackend()
    try:
        with torch.inference_mode():
            x = torch.randn(1, 12, 8, device="cuda:0")
            run = torch.compile(positional, backend=backend, fullgraph=True, dynamic=False)
            torch.testing.assert_close(run(x), positional(x))
            assert backend.stats()["exclusions"]["interleave_cuda_source"] == 1
            assert backend.stats()["plan_compiles"] == backend.stats()["folded_executions"] == 0
    finally:
        backend.close()
