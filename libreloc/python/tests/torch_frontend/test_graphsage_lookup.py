import pytest
import torch
from reloc_torch import RelocBackend, import_graph


def aggregate(x, ids, edges):
    y = x.index_select(0, ids).half().cuda()
    i = edges.cuda()
    values = y.index_select(0, i).float()
    return y, torch.zeros_like(y, dtype=torch.float32).index_add_(0, i, values)


@pytest.mark.gpu
@torch.no_grad()
def test_model_boundary():
    backend = RelocBackend(compute_backend="inductor")
    run = torch.compile(aggregate, backend=backend, dynamic=True, fullgraph=True)
    x, edges = torch.randn(100, 16), torch.tensor([1, 0])
    for length in (4, 9):
        ids = torch.arange(length) % 3
        torch.testing.assert_close(run(x, ids, edges), aggregate(x, ids, edges))
    assert backend.stats()["typed_executions"] >= 2
    backend.close()


def test_escaping_rows():
    def escape(x, ids):
        rows = x.index_select(0, ids)
        return rows, rows.half().cuda()
    report = import_graph(torch.fx.symbolic_trace(escape), (torch.randn(8, 3), torch.arange(4)))
    assert not report.candidates
    assert "escaping_intermediate" in {e.reason for e in report.exclusions}


def test_compiled_indexed_prefix_on_cpu(compiler):
    import os
    import subprocess

    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from reloc_torch.mlir_emit import emit_mlir

    args = torch.randn(100, 16), torch.tensor([2, 1, 0, 2]), torch.tensor([1, 0])
    gm = torch.fx.symbolic_trace(aggregate)
    FakeTensorProp(gm).propagate(*args)
    candidate, = import_graph(gm, args).candidates
    assert candidate.index == "ids"
    ir = emit_mlir(candidate.recipe)
    assert ir.count("reloc.index_select") == 1
    assert ir.count("reloc.cast") == 1
    result = subprocess.run([os.environ["SYM_OPT"], "--reloc-fold"],
                            input=ir, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("reloc.indexed_plan_result") == 1
    assert "reloc.fallback" not in result.stdout
    assert compiler.compile(candidate.recipe).wire_version == 2
