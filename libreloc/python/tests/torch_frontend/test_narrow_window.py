"""A narrow range is checked before it can become a slice."""
import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir


def narrow(x):
    return x.narrow(-1, -4, 3).to("cuda:0")


def capture(fn, *args):
    gm = torch.fx.symbolic_trace(fn)
    return gm, import_graph(gm, args)


@pytest.mark.parametrize("fn", [
    narrow,
    lambda x: torch.narrow(x, 1, 2, 3).to("cuda"),
    lambda x: torch.narrow(input=x, dim=1, start=2, length=3).to("cuda"),
    lambda x: torch.ops.aten.narrow.default(x, -1, -4, 3).to("cuda"),
])
def test_narrow_compiles_to_checked_slice(fn, compiler):
    import pyreloc
    from reloc_torch.transport import _storage_view
    x = torch.arange(66, dtype=torch.float32).reshape(11, 6)
    _, report = capture(fn, x)
    candidate, = report.candidates
    _, sliced = capture(lambda x: x[:, 2:5].to("cuda"), x)
    # A full-axis slice is a redundant window. Compare the actual maps.
    assert "reloc.window %x axis 1 start 2 count 3 step 1" in emit_mlir(candidate.recipe)
    compiled = compiler.compile(candidate.recipe)
    expected = compiler.compile(sliced.candidates[0].recipe)
    assert compiled.manifest["results"] == expected.manifest["results"]
    assert compiled.decoded_plan.transfer_axes == expected.decoded_plan.transfer_axes
    for source in (x, x + 101):
        bound, view = compiled.decoded_plan.bind_source(_storage_view(source, "host", -1))
        assert (view.base, view.offset_bytes) == (source.data_ptr(), 8)
        assert bound.total_bytes == 11 * 3 * 4
        out = torch.empty(11, 3)
        pyreloc.execute_transfer(pyreloc.make_transfer(
            bound, view, _storage_view(out, "host", -1), "h2d"), owners=(source, out))
        assert torch.equal(out, source[:, 2:5])


@pytest.mark.parametrize("dim,start,length", [
    (1, -7, 1), (1, 7, 0), (1, 5, 2), (1, 0, -1), (1, 6, 1), (2, 0, 1),
])
def test_invalid_narrow_preserves_eager_exception(dim, start, length):
    def invalid(x):
        return torch.narrow(x, dim, start, length).to("cuda")
    x = torch.ones(11, 6)
    gm, report = capture(invalid, x)
    assert not report.candidates
    assert ("narrow_bounds" if dim == 1 else "unsupported_view_dimension") in {
        e.reason for e in report.exclusions}
    with pytest.raises((RuntimeError, IndexError)) as expected:
        invalid(x)
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        with pytest.raises(type(expected.value)) as actual:
            run(x)
        assert str(actual.value) == str(expected.value)
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


def test_empty_tensor_start_alias_and_parent_offset():
    def escaping(x):
        y = x.narrow(0, -11, 2)
        return y, y.to("cuda")
    x = torch.ones(11, 6)
    for fn, args, reason in [
        (lambda x: x.narrow(0, 11, 0).to("cuda"), (x,), "empty_window"),
        (lambda x, i: x.narrow(0, i, 3).to("cuda"), (x, torch.tensor(2)), "narrow_argument"),
        (lambda x, i: torch.ops.aten.narrow.Tensor(x, 0, i, 3).to("cuda"),
         (x, torch.tensor(2)), "narrow_argument"),
        (escaping, (x,), "escaping_intermediate"),
        (narrow, (x[1:],), "source_layout"),
    ]:
        _, report = capture(fn, *args)
        assert not report.candidates
        assert reason in {e.reason for e in report.exclusions}


def test_nested_offset(compiler):
    x = torch.ones(11, 6)
    _, report = capture(lambda x: x[1::2].narrow(0, -2, 2).to("cuda"), x)
    candidate, = report.candidates
    compiled = compiler.compile(candidate.recipe)
    assert compiled.manifest["results"][0]["base"] == 7 * 6
    assert compiled.decoded_plan.transfer_axes == ([2, 6], [12, 1])


@pytest.mark.gpu
def test_rejected_narrow_runs_original_graph(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("window_unsupported", "old exporter")
    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    x = torch.arange(66, dtype=torch.float32).reshape(11, 6)
    try:
        gm = torch.fx.symbolic_trace(narrow)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        assert torch.equal(run(x), narrow(x))
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [narrow, lambda x: torch.narrow(x, 0, 2, 3).to("cuda:0")])
def test_narrow_h2d(fn, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            for delta in (0, 23):
                x = torch.arange(66, dtype=torch.float16).reshape(11, 6) + delta
                torch.testing.assert_close(run(x), fn(x), rtol=0, atol=0, check_stride=True)
        stats = backend.stats()
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
        assert stats["runtime_executions"] == 2 and not stats["fallbacks"]
    finally:
        backend.close()
