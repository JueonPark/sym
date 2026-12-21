"""Compiler placement for fresh H2D concat and nearby retained graphs."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import ConcatRecipe
from reloc_torch.transport import _storage_view


def inputs(dtype=torch.float32):
    return (torch.arange(24, dtype=dtype).reshape(2, 3, 4),
            torch.arange(40, dtype=dtype).reshape(2, 5, 4) + 100)


def join(a, b):
    return torch.concat([a.to("cuda:0"), b.to("cuda:0")], axis=-2)


def permuted(a, b, c):
    x, y, z = a.to("cuda:0"), b.to("cuda:0"), c.to("cuda:0")
    return torch.concatenate([z, x, y], dim=1)


def recipe(fn, args):
    report = import_graph(torch.fx.symbolic_trace(fn), args)
    candidate, = report.candidates
    assert isinstance(candidate.recipe, ConcatRecipe)
    return candidate.recipe


@pytest.mark.parametrize("op", [torch.cat, torch.concat, torch.concatenate,
                                torch.ops.aten.cat.default, torch.ops.aten.concat.default,
                                torch.ops.aten.concatenate.default])
def test_aliases_share_one_normalized_recipe(op):
    def fn(x, y):
        return op((x.to("cuda:0"), y.to("cuda:0")), 1)

    assert recipe(fn, inputs()) == recipe(join, inputs())


def host(tensor):
    return _storage_view(tensor, "host", -1)


@pytest.mark.parametrize("axis", [0, 1, -1, -3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_byte_intervals_on_host(compiler, axis, dtype):
    def fn(a, b):
        return torch.cat([a.to("cuda:0"), b.to("cuda:0")], dim=axis)

    shape = [2, 3, 4]
    a = torch.randn(shape, dtype=dtype)
    shape[axis] = 7
    b = torch.randn(shape, dtype=dtype)
    r = recipe(fn, (a, b))
    assert r.axis == axis % 3
    assert f"reloc.concat %x0, %x1 axis {axis % 3}" in emit_mlir(r)
    artifact = compiler.compile(r)
    layout = artifact.concat
    expected = torch.cat([a, b], dim=axis)
    assert artifact.window.manifest["schema_version"] == 6
    assert layout.offsets == [0, a.nbytes // layout.rows]
    assert layout.pitch * layout.rows == expected.nbytes
    out = torch.empty_like(expected)
    layout.execute([host(a), host(b)], host(out), 0, (a, b, out))
    torch.testing.assert_close(out, expected, check_stride=True, rtol=0, atol=0)


def test_verify_every_buffer_before_first_write(compiler):
    import pyreloc

    a, b = inputs()
    artifact = compiler.compile(recipe(join, (a, b)))
    layout = artifact.concat
    out = torch.zeros(2, 8, 4)
    alias = out.flatten()[:a.numel()].reshape_as(a)
    for x, y, message in [(alias, b, "overlaps"), (a, b.transpose(0, 1), "descriptor")]:
        with pytest.raises(pyreloc.BindError, match=message):
            layout.execute([host(x), host(y)], host(out), 0, (x, y, out))
        assert not out.count_nonzero()
    with pytest.raises(pyreloc.BindError, match="source descriptor"):
        layout.execute([host(a), host(b[:, :, :1].expand_as(b))], host(out), 0, (a, b, out))
    assert not out.count_nonzero()
    for bad in ([0, 44], [0, 52], [0], [48, 0]):
        with pytest.raises(pyreloc.BindError):
            artifact.window._program.bind_concat(1, bad)


def test_rejected_concat_keeps_original(compiler, monkeypatch):
    gm = torch.fx.symbolic_trace(join)
    export = compiler._export

    def damaged(mlir, flags):
        plan, manifest = export(mlir, flags)
        return plan, dict(manifest, offsets=[0, 0])

    monkeypatch.setattr(compiler, "_export", damaged)
    backend = RelocBackend(compiler=compiler)
    try:
        assert backend(gm, inputs()).rewritten is gm
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


def escaping(a, b):
    x = a.to("cuda:0")
    return torch.cat([x, b.to("cuda:0")], 1), x


def explicit_out(a, b, dst):
    return torch.cat([a.to("cuda:0"), b.to("cuda:0")], dim=1, out=dst)


def test_exclusions():
    a, b = inputs()
    for fn, args, reason in [
        (escaping, (a, b), "escaping_intermediate"),
        (explicit_out, (a, b, torch.zeros(2, 8, 4)), "concat_out"),
        (join, (a, torch.empty(2, 0, 4)), "concat_empty"),
        (join, (a, b.half()), "concat_layout"),
    ]:
        report = import_graph(torch.fx.symbolic_trace(fn), args)
        assert reason in {e.reason for e in report.exclusions}
        assert not any(isinstance(c.recipe, ConcatRecipe) for c in report.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("pin", [True, False])
def test_fullgraph_changed_inputs_and_order(dtype, pin, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(permuted, backend=backend, dynamic=False, fullgraph=True)
            args = (*inputs(dtype), torch.randn(2, 1, 4, dtype=dtype))
            if pin:
                args = tuple(t.pin_memory() for t in args)
            first = run(*args)
            reference = permuted(*args)
            for t in args:
                t.add_(2)
            second = run(*args)
            assert first.data_ptr() != second.data_ptr()
            torch.testing.assert_close(first, reference, check_stride=True, rtol=0, atol=0)
            torch.testing.assert_close(second, permuted(*args), check_stride=True, rtol=0, atol=0)
        stats = backend.stats()
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
        assert stats["folded_executions"] == 2 and not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_original_paths_and_aliases(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("concat_input", "unsupported concat")

    backend = RelocBackend(compiler=compiler)
    a, b = inputs()
    try:
        dst = torch.zeros(2, 8, 4, device="cuda:0")
        run = backend(torch.fx.symbolic_trace(explicit_out), (a, b, dst))
        assert run(a, b, dst) is dst
        torch.testing.assert_close(dst, join(a, b))
        run = backend(torch.fx.symbolic_trace(escaping), (a, b))
        result, escaped = run(a, b)
        escaped.zero_()
        torch.testing.assert_close(result, join(a, b))
        empty = torch.empty(2, 0, 4)
        run = backend(torch.fx.symbolic_trace(join), (a, empty))
        torch.testing.assert_close(run(a, empty), join(a, empty))

        monkeypatch.setattr(compiler, "compile", reject)
        gm = torch.fx.symbolic_trace(join)
        before = backend.stats()["folded_executions"]
        run = backend(gm, (a, b))
        assert run.rewritten is gm
        torch.testing.assert_close(run(a, b), join(a, b))
        assert backend.stats()["folded_executions"] == before
    finally:
        backend.close()


@pytest.mark.gpu
def test_live_prefix_guard_and_overlapping_reads(cuda_device):
    backend = RelocBackend()
    try:
        # A shared CPU allocation is read-only. The destination must be fresh.
        _, b = inputs()
        a = b.flatten()[:24].reshape(2, 3, 4)
        run = backend(torch.fx.symbolic_trace(join), (a, b))
        torch.testing.assert_close(run(a, b), join(a, b), check_stride=True)
        assert backend.stats()["folded_executions"] == 1
        # Same result shape, different split. Never reuse the old prefix.
        left, right = torch.randn(2, 4, 4), torch.randn(2, 4, 4)
        torch.testing.assert_close(run(left, right), join(left, right))
        assert backend.stats()["fallbacks"] == {"concat_source": 1}
        assert backend.stats()["runtime_executions"] == 1
    finally:
        backend.close()


@pytest.mark.gpu
def test_gpu_only_stays_in_torch(cuda_device):
    gm = torch.fx.symbolic_trace(lambda x, y: torch.cat([x.relu(), y.relu()], dim=1))
    args = tuple(t.cuda() for t in inputs())
    # Dynamo supplies metadata even for producers outside the importer.
    for node, arg in zip((n for n in gm.graph.nodes if n.target == "relu"), args):
        node.meta["example_value"] = arg.relu()
    next(n for n in gm.graph.nodes if n.target is torch.cat).meta["example_value"] = gm(*args)
    report = import_graph(gm, args)
    assert not report.candidates
    assert "concat_gpu_only" in {e.reason for e in report.exclusions}
