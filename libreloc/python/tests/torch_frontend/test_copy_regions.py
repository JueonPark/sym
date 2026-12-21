"""Only a private sequence of proven writes may mutate the fresh tensor."""
import operator

import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import CopyRecipe
from reloc_torch.transport import _storage_view


def inputs(dtype=torch.float32):
    a = torch.arange(60, dtype=dtype).reshape(3, 4, 5)
    return a, a.reshape(3, 5, 4)  # shared read-only source bytes


def graph(*, second=1, observe=False, escape=False, external=False,
          nonblocking=False, dtype=torch.float32, factory=torch.full):
    # Build CUDA factory nodes without executing them on a CPU-only wheel.
    g = torch.fx.Graph()
    a, b = g.placeholder("a"), g.placeholder("b")
    shape = (2, 3, 6, 7)
    args = (shape, -7.) if factory is torch.full else (shape,)
    dst = g.placeholder("dst") if external else g.call_function(
        factory, args, dict(device="cuda:0", dtype=dtype))
    left = g.call_function(operator.getitem, (dst, (0, slice(None), slice(1, 5), slice(2, 7))))
    write = g.call_method("copy_", (left, a), dict(non_blocking=nonblocking))
    if observe:
        saved = g.call_method("clone", (dst,))
    right = g.call_function(operator.getitem, (dst, (second, slice(None), slice(5), slice(4))))
    g.call_method("copy_", (right, b))
    g.output((dst, saved) if observe else (dst, write) if escape else dst)
    return torch.fx.GraphModule({}, g)


def host(t):
    return _storage_view(t, "host", -1)


def compiled(compiler, dtype=torch.float32):
    report = import_graph(graph(dtype=dtype), inputs(dtype))
    candidate, = report.candidates
    assert isinstance(candidate.recipe, CopyRecipe)
    assert not report.exclusions
    assert "reloc.copy_regions %x0, %x1, %x2 origins [0, 1, 2, 3, 0, 0]" in emit_mlir(candidate.recipe)
    return compiler.compile(candidate.recipe)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_compiled_offsets_and_untouched_bytes(compiler, dtype):
    a, b = inputs(dtype)
    plan = compiled(compiler, dtype)
    assert plan.window.manifest["schema_version"] == 7
    assert plan.offsets == (9 * a.element_size(), 126 * a.element_size())
    dst = torch.arange(252, dtype=dtype).reshape(2, 3, 6, 7)
    expected = dst.clone()
    expected[0, :, 1:5, 2:7].copy_(a)
    expected[1, :, :5, :4].copy_(b)
    plan.copies.execute([host(a), host(b)], host(dst), 0, (a, b, dst))
    assert torch.equal(dst.view(torch.uint8), expected.view(torch.uint8))


def test_native_rejects_bad_offsets_and_alias_before_writing(compiler):
    import pyreloc

    plan = compiled(compiler)
    for offsets in ([36, 0], [35, 504], [36, 996], [36], [36, -4]):
        with pytest.raises(pyreloc.BindError):
            plan.window._program.bind_copies(offsets)
    dst = torch.full((2, 3, 6, 7), -7.)
    a, b = inputs()
    for bad in (dst.flatten()[:60].reshape_as(b), b.transpose(1, 2)):
        with pytest.raises(pyreloc.BindError):
            plan.copies.execute([host(a), host(bad)], host(dst), 0, (a, bad, dst))
        assert torch.all(dst == -7)


@pytest.mark.parametrize("options,reason", [
    (dict(second=0), "copy_overlap"),
    (dict(second=2), "copy_index"),
    (dict(observe=True), "copy_observer"),
    (dict(escape=True), "escaping_copy"),
    (dict(dtype=torch.float16), "copy_dtype"),
    (dict(nonblocking=True), "copy_options"),
])
def test_preserve_unproved_copies(options, reason):
    report = import_graph(graph(**options), inputs())
    assert not report.candidates
    assert reason in {e.reason for e in report.exclusions}


def test_external_destination():
    args = (*inputs(), torch.zeros(2, 3, 6, 7))
    assert not import_graph(graph(external=True), args).candidates


def test_wrong_disjoint_offset_keeps_original(compiler, monkeypatch):
    export = compiler._export

    def corrupt(mlir, flags):
        plan, manifest = export(mlir, flags)
        return plan, dict(manifest, offsets=[0, 504])

    monkeypatch.setattr(compiler, "_export", corrupt)
    backend = RelocBackend(compiler=compiler)
    gm = graph()
    try:
        assert backend(gm, inputs()).rewritten is gm
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_fullgraph_partial_writes_and_stream(dtype, cuda_device):
    def assemble(a, b):
        dst = torch.full((2, 3, 6, 7), -7., device="cuda:0", dtype=dtype)
        dst[0, :, 1:5, 2:7].copy_(a)
        dst[-1, :, :5, :4].copy_(b)
        return dst, dst

    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(assemble, backend=backend, dynamic=False, fullgraph=True)
            a, b = inputs(dtype)
            first, same = run(a, b)
            assert first is same
            expected = assemble(a, b)[0]
            second, _ = run((a + 9).pin_memory(), (b + 7).pin_memory())
            assert second.data_ptr() != first.data_ptr()
            assert torch.equal(first.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(second, assemble(a + 9, b + 7)[0])
        stats = backend.stats()
        assert stats["folded_executions"] == 2 and not stats["fallbacks"]
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
    finally:
        backend.close()


@pytest.mark.gpu
def test_eager_identity_and_versions(cuda_device, monkeypatch):
    gm = graph()
    backend = RelocBackend()
    args = inputs()
    try:
        run = backend(gm, args)
        original = torch.full
        seen = []

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            seen.append(result)
            return result

        monkeypatch.setattr(torch, "full", record)
        result = run(*args)
        assert result is seen[0]
        assert result._version == gm(*args)._version == 2
        assert backend.stats()["folded_executions"] == 1
    finally:
        backend.close()


@pytest.mark.gpu
def test_second_input_guard_falls_back_before_write(cuda_device):
    gm = graph()
    backend = RelocBackend()
    a, b = inputs()
    try:
        run = backend(gm, (a, b))
        changed = b.transpose(1, 2).contiguous().transpose(1, 2)
        result, expected = run(a, changed), gm(a, changed)
        assert torch.equal(result, expected)
        assert result._version == expected._version
        assert backend.stats()["fallbacks"] == {"unsupported_layout": 1}
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact_uses_original(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("copy_input", "unsupported writes")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    gm = graph()
    try:
        run = backend(gm, inputs())
        assert run.rewritten is gm
        assert torch.equal(run(*inputs()), gm(*inputs()))
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("options", [dict(second=0), dict(observe=True), dict(escape=True),
                                    dict(dtype=torch.float16), dict(external=True)])
def test_original_mutation_order(options, cuda_device):
    gm = graph(**options)
    backend = RelocBackend()
    args = inputs()
    if options.get("external"):
        args += (torch.full((2, 3, 6, 7), -7., device="cuda:0"),)
    try:
        run = backend(gm, args)
        assert run.rewritten is gm
        expected = gm(*(t.clone() for t in args))
        result = run(*args)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        if options.get("external"):
            assert result is args[-1]
        if options.get("escape"):
            assert result[1].data_ptr() == result[0][0, :, 1:5, 2:7].data_ptr()
    finally:
        backend.close()
