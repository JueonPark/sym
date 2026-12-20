import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.embedding_rows import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["plan_compiles"] == 1
    assert backend.stats()["dispatches"].get("embedding_rows/cpu_reference"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x, i):
        return torch.nn.functional.embedding(i, x, max_norm=1.).cuda()
    args = (torch.randn(12, 4), torch.tensor([2, 3]))
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "embedding_rows/cpu_reference" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_current_rows_and_bounds():
    x = torch.randn(8, 4)
    run = torch.compile(case, backend=RelocBackend(), fullgraph=True, dynamic=False)
    i = torch.tensor([[0, 1], [1, 0]])
    before = run(x, i)
    x.add_(1)
    torch.testing.assert_close(run(x, i), case(x, i))
    assert not before.equal(run(x, i))
    i[0, 0] = 8
    with pytest.raises((RuntimeError, IndexError)):
        run(x, i)
    torch.testing.assert_close(run(x, i[:0]), case(x, i[:0]))


@pytest.mark.gpu
@torch.no_grad()
def test_rejected_artifact_preserves_original(monkeypatch):
    from reloc_torch.artifact import UnsupportedRecipe

    def reject(recipe):
        raise UnsupportedRecipe("rejected_artifact", "test")

    backend = RelocBackend()
    monkeypatch.setattr(backend, "compile_recipe", reject)
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True, dynamic=False)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    stats = backend.stats()
    assert stats["exclusions"].get("rejected_artifact")
    assert stats["runtime_executions"] == stats["replaced_regions"] == 0
    backend.close()


def test_captured_plan_on_cpu(compiler):
    import os
    import subprocess

    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from reloc_torch import import_graph
    from reloc_torch.mlir_emit import emit_mlir

    args = inputs()
    gm = torch.fx.symbolic_trace(case)
    FakeTensorProp(gm).propagate(*args)
    candidate, = import_graph(gm, args).candidates
    ir = emit_mlir(candidate.recipe)
    assert "reloc.index_select" in ir
    assert "reloc.cast" in ir
    result = subprocess.run([os.environ["SYM_OPT"], "--reloc-fold"],
                            input=ir, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("reloc.indexed_plan_result") == 1
    assert "reloc.fallback" not in result.stdout
    assert compiler.compile(candidate.recipe).wire_version == 2
