"""Widths derived from source and other input sizes must stay symbolic."""
import json

import pytest
import torch
from torch.nn.functional import pad

from reloc_torch import RelocBackend, UnsupportedRecipe, compat
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.symbolic import GuardError


def widths(x, target):
    return 0, target.size(1) - x.size(1), 0, target.size(0) - x.size(0)


def capture(x, target):
    result = pad(x, widths(x, target), value=3.5)
    return torch.ops.aten._to_copy.default(result, device=torch.device("cuda:0"))


def candidate():
    gm = compat.symbolic_capture(capture, torch.ones(11, 7), torch.empty(14, 12))
    region, = import_graph(gm).candidates
    return gm, region


def test_plan_guard_reload_and_current_sizes(compiler):
    import pyreloc
    from reloc_torch.transport import _storage_view

    gm, region = candidate()
    ir = emit_mlir(region.recipe)
    assert "%sizes:" in ir and "{reloc.shape_input}" in ir
    assert ir.count("reloc.pad ") == 2
    assert "hi ((-1 * s1) + s2)" in ir and "hi ((-1 * s0) + s3)" in ir
    compiled = compiler.compile(region.recipe)
    assert compiled.manifest["size_inputs"] == ["s2", "s3"]
    assert compiled.wire_version == 0
    restored = CompiledRecipe.from_bytes(compiled.to_bytes())
    for h, w, height, width in [(11, 7, 14, 12), (19, 6, 19, 6), (7, 20, 8, 29)]:
        x = torch.arange(h * w, dtype=torch.float32).reshape(h, w)
        bindings = restored.bind_values(x, sizes=(width, height))
        assert bindings == dict(s0=h, s1=w, s2=width, s3=height)
        bound = restored.bind_layout(bindings)
        out = torch.empty(height, width)
        src, dst = (_storage_view(t, "host", -1) for t in (x, out))
        pyreloc.execute_transfer(pyreloc.make_transfer(bound, src, dst, "h2d"), owners=(x, out))
        assert torch.equal(out, pad(x, (0, width - w, 0, height - h), value=3.5))
    backend = RelocBackend(compiler=compiler)
    try:
        rewritten = backend(gm, (torch.ones(11, 7), torch.empty(14, 12))).rewritten
        assert "reloc_torch.transfer" in rewritten.code
        assert "constant_pad_nd" not in rewritten.code
    finally:
        backend.close()


def test_wrong_size_order_rejected(compiler):
    _, region = candidate()
    compiled = compiler.compile(region.recipe)
    payload = json.loads(compiled.to_bytes())
    payload["manifest"]["size_inputs"].reverse()
    with pytest.raises(RuntimeError, match="shape inputs"):
        CompiledRecipe.from_bytes(json.dumps(payload).encode())


@pytest.mark.parametrize("sizes,reason", [
    ((), "missing_symbol"), ((12,), "missing_symbol"), ((12, 0), "positive_extent"),
    ((True, 12), "positive_extent"), ((6, 12), "padding"), ((12, 10), "padding"),
    ((2**61, 18), "integer_overflow"),
])
def test_size_guard_before_allocation(compiler, sizes, reason):
    _, region = candidate()
    compiled = compiler.compile(region.recipe)
    with pytest.raises(GuardError, match=reason):
        compiled.bind_values(torch.ones(11, 7), sizes=sizes)


def test_source_derived_pad_retains_wire_and_fill(compiler):
    def run(x):
        return torch.ops.aten._to_copy.default(
            pad(x, (x.size(0) % 4, 0), value=-0.0), device=torch.device("cuda:0"))
    gm = compat.symbolic_capture(run, torch.ones(11, 7))
    region, = import_graph(gm).candidates
    compiled = compiler.compile(region.recipe)
    assert "size_inputs" not in compiled.manifest
    assert compiled.recipe.operations[0].fill.bits == 0x80000000
    for height in (11, 12, 13):
        bindings = compiled.bind_values(torch.ones(height, 7))
        assert compiled.bind_layout(bindings).total_bytes == height * (7 + height % 4) * 4


@pytest.mark.parametrize("fn", [
    lambda x: pad(x, (1, 1), mode="reflect").to("cuda"),
    lambda x: pad(x, (0, -1)).to("cuda"),
    lambda x: pad(x, (1, 0, 0, 1, 0, 1)).to("cuda"),
])
def test_unsupported_pad_stays_in_fx(fn):
    gm = torch.fx.symbolic_trace(fn)
    assert not import_graph(gm, (torch.ones(11, 7),)).candidates


@pytest.mark.gpu
@pytest.mark.parametrize("after_transfer, prepared", [(False, False), (True, False), (True, True)])
def test_dynamic_pad_one_capture_and_crop_fallback(cuda_device, after_transfer, prepared):
    def run(x, target):
        if after_transfer:
            return pad(x.to("cuda:0"), widths(x, target), value=3.5)
        return pad(x, widths(x, target), value=3.5).to("cuda:0")
    backend = RelocBackend(compute_backend="inductor", prepared_execution=prepared)
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
            for h, w, height, width in [(11, 7, 14, 12), (7, 21, 17, 28), (19, 12, 19, 12),
                                        (9, 6, 8, 15), (11, 7, 21, 19)]:
                x = torch.arange(h * w, dtype=torch.float32).reshape(h, w)
                target = torch.empty(height, width)
                actual = compiled(x, target)
                torch.testing.assert_close(actual, run(x, target), check_stride=True, rtol=0, atol=0)
            stats = backend.stats()
            assert stats["dynamo_compiles"] == stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["runtime_executions"] == 4
            assert stats["fallbacks"] == {"padding": 1}
            if prepared:
                assert stats["prepared_execution"]["legacy_bypasses"]["size_inputs"] == 4
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_export_executes_original_pad(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("unsupported_signature", "old exporter")
    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    gm, _ = candidate()
    args = torch.ones(11, 7), torch.empty(14, 12)
    try:
        run = backend(gm, args)
        assert run.rewritten is gm
        assert torch.equal(run(*args), gm(*args))
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()
