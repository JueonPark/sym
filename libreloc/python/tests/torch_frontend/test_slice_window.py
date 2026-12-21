"""A source slice becomes a bounded window on the original allocation."""
import json

import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe, compat
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.compiler import CompilerClient
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir


def capture(fn, x):
    gm = torch.fx.symbolic_trace(fn)
    return gm, import_graph(gm, (x,))


def sample(x):
    return x[1:-2:2].transpose(0, 1).contiguous().to("cuda:0")


def test_compiled_window_replaces_the_entire_chain(compiler):
    x = torch.arange(66, dtype=torch.float32).reshape(11, 6)
    gm, report = capture(sample, x)
    candidate, = report.candidates
    mlir = emit_mlir(candidate.recipe)
    assert "reloc.window %x axis 0 start 1 count 4 step 2" in mlir
    assert "reloc.transpose" in mlir
    compiled = compiler.compile(candidate.recipe)
    assert compiled.wire_version == 3
    assert compiled.manifest["results"][0]["base"] == 6
    assert compiled.manifest["results"][0]["shape"] == [6, 4]
    restored = CompiledRecipe.from_bytes(compiled.to_bytes())
    assert restored.recipe == compiled.recipe
    with pytest.raises(UnsupportedRecipe, match="window_source_required"):
        restored.bind_layout({})
    backend = RelocBackend(compiler=compiler)
    try:
        fn = backend(gm, (x,))
        assert "reloc_torch.transfer" in fn.rewritten.code
        assert "getitem" not in fn.rewritten.code
        assert "transpose" not in fn.rewritten.code
        assert "getitem" in gm.code
        assert backend.stats()["plan_compiles"] == backend.stats()["replaced_regions"] == 1
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


@pytest.mark.parametrize("fn, reference", [
    (lambda x: x[1:-2:2].to("cuda"), lambda x: x[1:-2:2]),
    (lambda x: x[-80:80:3].to("cuda"), lambda x: x[::3]),
    (lambda x: x[..., 1::2].to("cuda"), lambda x: x[:, 1::2]),
    (lambda x: x[2:5].to("cuda"), lambda x: x[2:5]),
    (lambda x: x[1::3, :-1].to("cuda"), lambda x: x[1::3, :-1]),
    (lambda x: x[1:][::2].to("cuda"), lambda x: x[1::2]),
    (lambda x: torch.ops.aten.slice.Tensor(x, -1, 2, None, 2).to("cuda"), lambda x: x[:, 2::2]),
    (sample, lambda x: x[1:-2:2].T),
])
def test_checked_host_view_and_current_storage(fn, reference, compiler):
    import pyreloc
    from reloc_torch.transport import _storage_view
    x = torch.arange(66, dtype=torch.float16).reshape(11, 6)
    _, report = capture(fn, x)
    candidate, = report.candidates
    compiled = compiler.compile(candidate.recipe)
    for source in (x, x + 17):
        want = reference(source)
        bound, view = compiled.decoded_plan.bind_source(_storage_view(source, "host", -1))
        assert view.base == source.data_ptr()
        assert view.offset_bytes == want.storage_offset() * x.element_size()
        assert bound.total_bytes == want.numel() * x.element_size()
        out = torch.empty(want.shape, dtype=x.dtype)
        request = pyreloc.make_transfer(bound, view, _storage_view(out, "host", -1), "h2d")
        pyreloc.execute_transfer(request, owners=(source, out))
        assert torch.equal(out, want)
    bad = pyreloc.BufferView(x.data_ptr(), 8, 0, [11, 6], [6, 1], 2, "host")
    with pytest.raises(pyreloc.BindError):
        compiled.decoded_plan.bind_source(bad)


@pytest.mark.parametrize("fn, reason", [
    (lambda x: x[7:2].to("cuda"), "empty_window"),
    (lambda x: x[::2].to("cuda", non_blocking=True), "nonblocking_unavailable"),
    (lambda x: x[::2].to("cuda", dtype=torch.float16), "window_chain_unsupported"),
    (lambda x: x[[0, 2]].to("cuda"), "unsupported_indexing"),
    (lambda x: x[::2].transpose(0, 1).to("cuda"), "destination_layout"),
])
def test_original_graph_retained(fn, reason):
    x = torch.ones(11, 6)
    gm, report = capture(fn, x)
    assert not report.candidates
    assert reason in {e.reason for e in report.exclusions}
    backend = RelocBackend()
    try:
        assert backend(gm, (x,)).rewritten is gm
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


def test_cache_and_archive_require_the_same_window_map(tmp_path, compiler):
    client = CompilerClient(compiler.executable, cache_dir=tmp_path)

    def compile_slice(start, end, step):
        _, report = capture(lambda x: x[start:end:step].to("cuda"), torch.ones(11, 6))
        candidate, = report.candidates
        return client.compile(candidate.recipe)

    expected = compile_slice(1, 9, 2)
    assert compile_slice(-10, -2, 2).plan_bytes == expected.plan_bytes
    assert client.cache_stats()["hits"] == 1
    for other in (compile_slice(2, 10, 2), compile_slice(1, 5, 1)):
        # Substitute a valid artifact with the same logical output shape,
        # changing only the offset or stride. Both digests still match.
        payload = json.loads(expected.to_bytes())
        payload["plan_base64"] = json.loads(other.to_bytes())["plan_base64"]
        for key in ("plan_sha256", "results"):
            payload["manifest"][key] = other.manifest[key]
        with pytest.raises(RuntimeError, match="map disagrees"):
            CompiledRecipe.from_bytes(json.dumps(payload).encode())
    assert client.cache_stats()["misses"] == 3


def test_symbolic_and_escaping_slice_are_not_specialized():
    def escaped(x):
        y = x[1::2]
        return y, y.to("cuda")
    _, report = capture(escaped, torch.ones(11, 6))
    assert not report.candidates
    assert "escaping_intermediate" in {e.reason for e in report.exclusions}
    gm = compat.symbolic_capture(lambda x: torch.ops.aten._to_copy.default(
        x[1::2], device=torch.device("cuda:0")), torch.ones(11, 6))
    report = import_graph(gm)
    assert not report.candidates
    assert "symbolic_window" in {e.reason for e in report.exclusions}


def test_rejected_artifact_keeps_graph(compiler, monkeypatch):
    def reject(recipe):
        raise UnsupportedRecipe("window_unsupported", "old exporter")
    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    gm = torch.fx.symbolic_trace(sample)
    try:
        assert backend(gm, (torch.ones(11, 6),)).rewritten is gm
        assert backend.stats()["exclusions"]["window_unsupported"] == 1
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [sample, lambda x: x[1::2, 2::3].to("cuda:0")])
def test_slice_real_blocking_h2d(fn, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False, backend=backend)
            for delta in (0, 21):
                x = torch.arange(66, dtype=torch.float32).reshape(11, 6) + delta
                out = compiled(x)
                torch.testing.assert_close(out, fn(x), rtol=0, atol=0, check_stride=True)
                assert out.storage_offset() == 0
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["runtime_executions"] == 2 and not stats["fallbacks"]
    finally:
        backend.close()
