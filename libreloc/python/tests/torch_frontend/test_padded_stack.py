"""The padded batch crosses one compiler and one FX replacement boundary."""
from dataclasses import replace

import pytest
import torch
from torch.nn.functional import pad

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import StackRecipe
from reloc_torch.window_artifact import admit_placement


def inputs(dtype=torch.float32):
    return (torch.arange(6, dtype=dtype).reshape(2, 3),
            torch.arange(6, dtype=dtype).reshape(3, 2) + 10)


def batch(a, b):
    x = pad(a.to("cuda:0"), (0, 0, 0, 1), value=1.5)
    y = pad(b.to("cuda:0"), (1, 0), value=-2.5)
    return torch.stack([y, x], dim=-3)


def equal(a, b):
    return torch.stack([a.to("cuda:0"), b.to("cuda:0")])


def candidate(fn, args):
    region, = import_graph(torch.fx.symbolic_trace(fn), args).candidates
    assert isinstance(region.recipe, StackRecipe)
    return region


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("fn", [batch, equal])
def test_compiled_batch_slots(compiler, fn, dtype):
    a, b = inputs(dtype)
    if fn is equal:
        b = a + 17
    region = candidate(fn, (a, b))
    recipe = region.recipe
    mlir = emit_mlir(recipe).encode()
    assert b"reloc.stack " in mlir and b" axis 0 :" in mlir
    artifact = compiler.compile(recipe)
    width = (9 if fn is batch else 6) * a.element_size()
    assert artifact.offsets == (0, width)
    assert [bound.total_bytes for bound in artifact.layouts] == [width, width]
    assert artifact.window.manifest["batch"]["shape"] == [2, 3 if fn is batch else 2, 3]
    if fn is batch:
        assert region.source == "b" and region.parameters == ("a",)
        assert [layout.pad_regions[0][:3] for layout in artifact.layouts] == [(1, 1, 0), (0, 0, 1)]
    else:
        assert all(not layout.pad_regions for layout in artifact.layouts)


def test_reject_tampered_slot_maps(compiler):
    recipe = candidate(batch, inputs()).recipe
    window = compiler.compile(recipe).window
    mlir = emit_mlir(recipe).encode()
    for offsets in ([0, 0], [0, 37], [36, 0], [0]):
        with pytest.raises(UnsupportedRecipe, match="offset"):
            admit_placement(recipe, mlir, window.plan, dict(window.manifest, offsets=offsets))
    with pytest.raises(UnsupportedRecipe, match="descriptors"):
        admit_placement(recipe, mlir, window.plan, dict(window.manifest, batch={}))
    slot = recipe.slots[0]
    op, = slot.operations
    changed = replace(slot, operations=(replace(op, fill=replace(op.fill, bits=0)),))
    with pytest.raises(UnsupportedRecipe, match="map disagrees"):
        admit_placement(replace(recipe, slots=(changed, recipe.slots[1])), mlir, window.plan, window.manifest)


def test_corrupt_manifest_cannot_register(compiler, monkeypatch):
    export = compiler._export

    def corrupt(mlir, flags):
        plan, manifest = export(mlir, flags)
        return plan, dict(manifest, offsets=[0, 0])

    monkeypatch.setattr(compiler, "_export", corrupt)
    backend = RelocBackend(compiler=compiler)
    gm = torch.fx.symbolic_trace(batch)
    try:
        assert backend(gm, inputs()).rewritten is gm
        stats = backend.stats()
        assert stats["fold_failures"] == {"invalid_artifact": 1}
        assert stats["live_handles"] == stats["folded_executions"] == 0
    finally:
        backend.close()


def test_stack_exclusions_keep_single_transfer_boundaries():
    a, _ = inputs()

    def escaping(a, b):
        x, y = a.to("cuda:0"), b.to("cuda:0")
        return torch.stack([x, y]), x

    for fn, b, reason in [
        (lambda a, b: torch.stack([a.to("cuda:0"), b.to("cuda:0")], dim=-1), a + 1, "stack_axis"),
        (escaping, a + 1, "escaping_intermediate"),
        (equal, a.half(), "stack_layout"),
    ]:
        report = import_graph(torch.fx.symbolic_trace(fn), (a, b))
        assert reason in {e.reason for e in report.exclusions}
        assert not any(isinstance(c.recipe, StackRecipe) for c in report.candidates)


@pytest.mark.parametrize("reason", ["missing_artifact", "stack_chain"])
def test_missing_stack_keeps_original(compiler, monkeypatch, reason):
    def reject(recipe):
        if reason == "stack_chain":
            raise UnsupportedRecipe(reason, "unsupported stack")
        return None

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    gm = torch.fx.symbolic_trace(batch)
    try:
        assert backend(gm, inputs()).rewritten is gm
        stats = backend.stats()
        assert stats["fold_failures"] == {reason: 1}
        assert stats["folded_executions"] == stats["replaced_regions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_stack_runs_original(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("stack_chain", "declined batch")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        gm = torch.fx.symbolic_trace(batch)
        args = inputs()
        run = backend(gm, args)
        assert run.rewritten is gm
        torch.testing.assert_close(run(*args), batch(*args))
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_mixed_slots_and_corners(cuda_device):
    def mixed(x, y, z):
        a = pad(x.to("cuda:0"), (1, 1, 0, 2), value=0.75)
        b = pad(y.to("cuda:0"), (0, 0, 0, 0))
        return torch.ops.aten.stack.default([b, a, z.to("cuda:0")], 0)

    args = (torch.randn(3, 3, 4), torch.randn(3, 5, 6), torch.randn(3, 5, 6))
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(mixed), args)
        torch.testing.assert_close(run(*args), mixed(*args), rtol=0, atol=0, check_stride=True)
        assert backend.stats()["folded_executions"] == 1
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [batch, equal])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_stack_fullgraph_stream(fn, dtype, cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            a, b = inputs(dtype)
            if fn is equal:
                b = a + 17
            first = run(a, b)
            second = run(a + 2, b + 3)
            assert first.data_ptr() != second.data_ptr()
            torch.testing.assert_close(first, fn(a, b), rtol=0, atol=0, check_stride=True)
            torch.testing.assert_close(second, fn(a + 2, b + 3), rtol=0, atol=0, check_stride=True)
        stats = backend.stats()
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
        assert stats["folded_executions"] == 2 and not stats["fallbacks"]
        assert sum(stats["staging_decisions"].values()) == 4
    finally:
        backend.close()


@pytest.mark.gpu
def test_second_source_guard_before_dispatch(cuda_device):
    backend = RelocBackend()
    try:
        a, b = inputs()
        run = backend(torch.fx.symbolic_trace(batch), (a, b))
        a = torch.arange(7, dtype=a.dtype)[1:].reshape(2, 3)
        torch.testing.assert_close(run(a, b), batch(a, b))
        assert backend.stats()["fallbacks"] == {"storage_offset": 1}
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()
