import pytest
import torch
from reloc_torch import RelocBackend
from bench.issue333.gather_rows import case, inputs


@pytest.mark.gpu
@torch.no_grad()
def test_transfer():
    backend = RelocBackend(compute_backend="inductor")
    args = inputs()
    result = torch.compile(case, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, case(*args), check_stride=True, rtol=0, atol=0)
    assert backend.stats()["plan_compiles"] == 1
    assert backend.stats()["dispatches"].get("gather_rows/cpu_reference"), backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_original_path():
    backend = RelocBackend()
    def original(x, i):
        return x.gather(0, i).cuda()
    args = (torch.ones(8), torch.tensor([4, 1]))
    result = torch.compile(original, backend=backend, fullgraph=True)(*args)
    torch.testing.assert_close(result, original(*args), check_stride=True, equal_nan=True)
    assert "gather_rows/cpu_reference" not in backend.stats()["dispatches"]
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_validate_before_linearization():
    x, i = inputs()
    backend = RelocBackend()
    run = torch.compile(case, backend=backend, fullgraph=True, dynamic=False)
    for v in (1, 0, 255):
        i.fill_(v)
        torch.testing.assert_close(run(x, i), case(x, i))
    for invalid in (-1, 256):
        i[0, 0] = invalid
        with pytest.raises(RuntimeError):
            run(x, i)
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_prepared_and_partial_axis():
    backend = RelocBackend(prepared_execution=True)
    x = torch.arange(24, dtype=torch.float32).view(6, 4)
    i = torch.tensor([[3, 0], [1, 1]])

    def fn(x, i):
        return x.gather(0, i).cuda()

    run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(run(x, i), fn(x, i))
    torch.testing.assert_close(run(x, i[:0]), fn(x, i[:0]))
    backend.close()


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
