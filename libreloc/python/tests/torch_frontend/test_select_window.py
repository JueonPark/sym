"""One scalar index drops exactly one source axis before a blocking copy."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir


def plane(x):
    return torch.select(x, -2, -2).to("cuda:0")


def capture(fn, x):
    gm = torch.fx.symbolic_trace(fn)
    return gm, import_graph(gm, (x,))


@pytest.mark.parametrize("fn, view", [
    (plane, lambda x: x[:, 2]),
    (lambda x: x.select(1, 0).to("cuda"), lambda x: x[:, 0]),
    (lambda x: torch.select(input=x, dim=0, index=4).to("cuda"), lambda x: x[-1]),
    (lambda x: torch.ops.aten.select.int(x, 1, -4).to("cuda"), lambda x: x[:, 0]),
    (lambda x: x[0].to("cuda"), lambda x: x[0]),
    (lambda x: x[-1].to("cuda"), lambda x: x[-1]),
    (lambda x: x[..., -1].to("cuda"), lambda x: x[..., -1]),
    (lambda x: x[1::2, -1, ::2].to("cuda"), lambda x: x[1::2, -1, ::2]),
    (lambda x: x.select(0, -1)[0].to("cuda"), lambda x: x[-1, 0]),
])
def test_select_map_and_reload(fn, view, compiler):
    import pyreloc
    from reloc_torch.transport import _storage_view
    x = torch.arange(120, dtype=torch.float16).reshape(5, 4, 6)
    _, report = capture(fn, x)
    candidate, = report.candidates
    ir = emit_mlir(candidate.recipe)
    assert "reloc.window" in ir and "reloc.reshape" in ir
    compiled = CompiledRecipe.from_bytes(compiler.compile(candidate.recipe).to_bytes())
    result, = compiled.manifest["results"]
    assert result["shape"] == list(view(x).shape)
    assert result["base"] == view(x).storage_offset()
    for source in (x, x + 123):
        expected = view(source)
        bound, src = compiled.decoded_plan.bind_source(_storage_view(source, "host", -1))
        assert src.base == source.data_ptr()
        assert src.offset_bytes == expected.storage_offset() * x.element_size()
        assert bound.total_bytes == expected.nbytes
        out = torch.empty(expected.shape, dtype=expected.dtype)
        pyreloc.execute_transfer(pyreloc.make_transfer(
            bound, src, _storage_view(out, "host", -1), "h2d"), owners=(source, out))
        assert torch.equal(out, expected)


@pytest.mark.parametrize("fn", [
    lambda x: x[5].to("cuda"),
    lambda x: x[:, -5].to("cuda"),
    lambda x: torch.select(x, 1, 4).to("cuda"),
    lambda x: x.select(-4, 0).to("cuda"),
])
def test_select_errors_are_not_clipped(fn):
    x = torch.ones(5, 4, 6)
    gm, report = capture(fn, x)
    assert not report.candidates
    assert "select_bounds" in {e.reason for e in report.exclusions}
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        with pytest.raises(IndexError) as eager:
            fn(x)
        with pytest.raises(IndexError) as actual:
            run(x)
        assert str(actual.value) == str(eager.value)
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


def test_odd_inner_stride_after_select(compiler):
    x = torch.ones(4, 2, 5)
    _, report = capture(lambda x: x[::2, -1, ::2].to("cuda"), x)
    region, = report.candidates
    artifact = compiler.compile(region.recipe)
    assert artifact.manifest["results"][0]["base"] == 5
    assert artifact.decoded_plan.transfer_axes == ([2, 3], [20, 2])


def test_mutation_of_another_selected_alias_blocks_folding():
    def mutated(x):
        other = x[:, 0]
        selected = x.select(1, 0)
        other.add_(1)
        return selected.to("cuda")
    _, report = capture(mutated, torch.ones(5, 4, 6))
    assert not report.candidates
    assert "mutation" in {e.reason for e in report.exclusions}


def test_scalar_advanced_and_escaping_indices():
    def escaping(x):
        y = x[:, 1]
        return y, y.to("cuda")
    x = torch.ones(5, 4, 6)
    for fn, arg, reason in [
        (lambda x: x[0].to("cuda"), torch.ones(4), "rank_zero"),
        (lambda x: x[True].to("cuda"), x, "unsupported_indexing"),
        (lambda x: x[[1]].to("cuda"), x, "unsupported_indexing"),
        (lambda x: x[0, 1].to("cuda"), x, "unsupported_indexing"),
        (escaping, x, "escaping_intermediate"),
    ]:
        _, report = capture(fn, arg)
        assert not report.candidates
        assert reason in {e.reason for e in report.exclusions}


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [
    plane, lambda x: x[:, 1].to("cuda:0"), lambda x: x[-1].to("cuda:0"),
    lambda x: x[::2, -1, ::2].to("cuda:0"),
])
def test_selected_plane_h2d(fn, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            for delta in (0, 17):
                x = torch.arange(100, dtype=torch.float32).reshape(5, 4, 5) + delta
                torch.testing.assert_close(run(x), fn(x), rtol=0, atol=0, check_stride=True)
        stats = backend.stats()
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
        assert stats["runtime_executions"] == 2 and not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_select_keeps_the_graph(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("window_unsupported", "old exporter")
    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    x = torch.arange(120, dtype=torch.float32).reshape(5, 4, 6)
    gm = torch.fx.symbolic_trace(plane)
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        assert torch.equal(run(x), plane(x))
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()
