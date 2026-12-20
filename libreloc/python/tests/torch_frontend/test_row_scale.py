import pytest
import torch
from reloc_torch import RelocBackend


@pytest.mark.gpu
@pytest.mark.parametrize("on_device", [True, False])
@torch.no_grad()
def test_rows(on_device):
    def restore(q, s):
        if on_device:
            a = q.to("cuda", non_blocking=True)
            b = s.to("cuda", non_blocking=True)
            return (a.float() * b[:, None]).half()
        return (q.float() * s.unsqueeze(1)).half().cuda()

    q = torch.arange(-128, 128, dtype=torch.int8).reshape(4, 64).pin_memory()
    s = torch.tensor([1., 1.00048828125, 2**-20, .1]).pin_memory()
    backend = RelocBackend(compute_backend="inductor")
    run = torch.compile(restore, backend=backend, fullgraph=True)
    torch.testing.assert_close(run(q, s), restore(q, s), rtol=0, atol=0)
    assert backend.stats()["typed_executions"] == 1, backend.stats()
    backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_wrong_axis():
    backend = RelocBackend()
    fn = lambda q, s: (q.float() * s[None, :]).half().cuda()
    q, s = torch.ones(3, 4, dtype=torch.int8), torch.arange(4.)
    torch.testing.assert_close(torch.compile(fn, backend=backend)(q, s), fn(q, s))
    assert not backend.stats()["typed_executions"]


def test_captured_plan_on_cpu(compiler):
    import os
    import subprocess

    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    from reloc_torch import import_graph
    from reloc_torch.mlir_emit import emit_mlir
    from bench.issue333.row_scale import restore

    args = (torch.ones(8, 4, dtype=torch.int8), torch.ones(8))
    gm = torch.fx.symbolic_trace(restore)
    FakeTensorProp(gm).propagate(*args)
    candidate, = import_graph(gm, args).candidates
    ir = emit_mlir(candidate.recipe)
    assert "reloc.dequantize" in ir
    assert "reloc.cast" in ir
    result = subprocess.run([os.environ["SYM_OPT"], "--reloc-fold"],
                            input=ir, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("reloc.typed_plan_result") == 1
    assert "reloc.fallback" not in result.stdout
    assert compiler.compile(candidate.recipe).wire_version == 1
