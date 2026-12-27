"""Only the CPU row lookup, narrowing and upload belong to the indexed plan."""
import os
import subprocess

import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe, import_graph
from reloc_torch.mlir_emit import emit_mlir


def aggregate(x, ids, edges):
    rows = x.index_select(0, ids).half().cuda()
    i = edges.cuda()
    values = rows.index_select(0, i).float()
    return rows, torch.zeros_like(rows, dtype=torch.float32).index_add_(0, i, values)


def inputs():
    return torch.randn(100, 16), torch.tensor([2, 1, 0, 2]), torch.tensor([1, 0])


@pytest.mark.gpu
@torch.inference_mode()
def test_model_boundary(cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        run = torch.compile(aggregate, backend=backend, dynamic=True, fullgraph=True)
        x, _, edges = inputs()
        with torch.cuda.stream(torch.cuda.Stream()):
            for length in (4, 9):
                ids = torch.arange(length) % 3
                for offset in (0, 11):
                    ids.add_(offset)
                    torch.testing.assert_close(run(x, ids, edges), aggregate(x, ids, edges),
                                               check_stride=True, rtol=0, atol=0)
        stats = backend.stats()
        assert stats["folded_executions"] == stats["native_executions"] == 4
        assert stats["inductor_executions"] == 4
        assert stats["typed_payload_bytes"] == 2 * (4 + 9) * x.size(1) * 2
        assert not stats["fallbacks"]
    finally:
        backend.close()


def test_escaping_rows():
    def escape(x, ids, edges):
        selected = x.index_select(0, ids)
        return selected, selected.half().cuda().index_select(0, edges.cuda())

    report = import_graph(torch.fx.symbolic_trace(escape), inputs())
    assert not report.candidates
    assert "escaping_intermediate" in {e.reason for e in report.exclusions}


@pytest.mark.parametrize("target", ["features", "indices", "upload"])
def test_alias_write_keeps_lookup(target):
    def mutate(x, ids, edges):
        selected = x.index_select(0, ids)
        if target == "indices":
            ids.view(-1).zero_()
        rows = selected.half().cuda()
        if target != "indices":
            (x if target == "features" else rows).view(-1).zero_()
        return rows.index_select(0, edges.cuda())

    report = import_graph(torch.fx.symbolic_trace(mutate), inputs())
    assert not report.candidates
    assert {"mutation", "unknown_side_effect"} & {e.reason for e in report.exclusions}


def test_two_host_lookups_are_not_a_single_lookup():
    def twice(x, ids, edges):
        return x.index_select(0, ids).index_select(0, edges).half().cuda()

    report = import_graph(torch.fx.symbolic_trace(twice), inputs())
    assert not report.candidates
    assert "unsupported_index_select" in {e.reason for e in report.exclusions}


def test_compiled_indexed_prefix_on_cpu(compiler):
    gm = torch.fx.symbolic_trace(aggregate)
    candidate, = import_graph(gm, inputs()).candidates
    assert candidate.index == "ids"
    assert candidate.members == ("index_select", "half", "cuda")
    ir = emit_mlir(candidate.recipe)
    assert ir.count("reloc.index_select") == 1
    assert ir.count("reloc.cast") == 1
    result = subprocess.run([os.environ["SYM_OPT"], "--reloc-fold"],
                            input=ir, capture_output=True, text=True, check=True)
    assert result.stdout.count("reloc.indexed_plan_result") == 1
    assert "reloc.fallback" not in result.stdout
    assert compiler.compile(candidate.recipe).wire_version == 2


@pytest.mark.gpu
def test_invalid_ids_before_dispatch(backend, cuda_device):
    x, ids, edges = inputs()
    run = backend(torch.fx.symbolic_trace(aggregate), (x, ids, edges))
    for invalid in (-1, x.size(0)):
        ids[0] = invalid
        with pytest.raises((IndexError, RuntimeError), match="out of|bounds"):
            run(x, ids, edges)
    stats = backend.stats()
    assert stats["fallbacks"] == {"index_out_of_range": 2}
    assert stats["runtime_executions"] == stats["folded_executions"] == 0


@pytest.mark.gpu
def test_compiler_rejection_preserves_graph(backend, compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected indexed artifact")

    monkeypatch.setattr(compiler, "compile", reject)
    gm = torch.fx.symbolic_trace(aggregate)
    args = inputs()
    run = backend(gm, args)
    assert run.rewritten is gm
    torch.testing.assert_close(run(*args), aggregate(*args), rtol=0, atol=0)
    assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
    assert backend.stats()["folded_executions"] == 0
