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
    try:
        run = torch.compile(restore, backend=backend, fullgraph=True)
        torch.cuda.synchronize()
        torch.testing.assert_close(run(q, s), restore(q, s), rtol=0, atol=0)
        assert backend.stats()["typed_executions"] == 1, backend.stats()
    finally:
        backend.close()


@pytest.mark.gpu
@torch.no_grad()
def test_wrong_axis():
    backend = RelocBackend()
    fn = lambda q, s: (q.float() * s[None, :]).half().cuda()
    q, s = torch.ones(3, 4, dtype=torch.int8), torch.arange(4.)
    try:
        torch.testing.assert_close(torch.compile(fn, backend=backend)(q, s), fn(q, s))
        assert not backend.stats()["typed_executions"]
    finally:
        backend.close()


def test_captured_plan_on_cpu(compiler):
    import os
    import subprocess

    from reloc_torch import import_graph
    from reloc_torch.mlir_emit import emit_mlir

    def restore(q, s):
        return (q.float() * s.unsqueeze(1)).half().cuda()

    args = (torch.ones(8, 4, dtype=torch.int8), torch.ones(8))
    gm = torch.fx.symbolic_trace(restore)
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


def upload_pair(q, s):
    a = q.to('cuda:0', non_blocking=True)
    b = s.to('cuda:0', non_blocking=True)
    return (a.float() * b[:, None]).half()


@pytest.mark.parametrize('fn', [
    lambda q, s: (q.float() * s[:, None]).half().cuda(),
    lambda q, s: (q.float() * s.unsqueeze(-1)).half().cuda(),
    lambda q, s: (q.float() * s.unsqueeze(dim=1)).half().cuda(),
])
def test_simple_fx_and_invalid_inputs(fn):
    from reloc_torch import import_graph
    from reloc_torch.recipe import Dequantize, Cast

    gm = torch.fx.symbolic_trace(fn)
    q = torch.ones(3, 4, dtype=torch.int8)
    s = torch.ones(3)
    before = gm.code
    report = import_graph(gm, (q, s))
    candidate, = report.candidates
    dequant, cast = candidate.recipe.operations
    assert isinstance(dequant, Dequantize) and dequant.axis == 0
    assert cast == Cast('float16', 'ieee_rne')
    assert not report.exclusions and gm.code == before
    for codes, scales in [(q.t(), torch.ones(4)), (q, s[:1]), (q, s.half()),
                          (q, torch.ones(6)[::2]), (q, torch.ones(3, 1)), (q.short(), s)]:
        assert not import_graph(gm, (codes, scales)).candidates


def test_observable_values_and_wrong_axis_stay_unfused():
    from reloc_torch import import_graph

    def visible(q, s):
        fp32 = q.float() * s[:, None]
        return fp32.half().cuda(), fp32

    args = (torch.ones(3, 3, dtype=torch.int8), torch.ones(3))
    for fn in (visible, lambda q, s: (q.float() * s[None, :]).half().cuda(),
               lambda q, s: (q.float() * s.unsqueeze(0)).half().cuda()):
        assert not import_graph(torch.fx.symbolic_trace(fn), args).candidates


@pytest.mark.gpu
def test_fused_pair_and_changed_scales(cuda_device):
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        q = torch.arange(-128, 128, dtype=torch.int8).repeat(8, 1).pin_memory()
        scales = torch.tensor([1., 1 + 2**-11, 1 + 3*2**-11, 2**-25,
                               3*2**-25, 65504., 0.1, 2**-126], pin_memory=True)
        backend = RelocBackend(compute_backend='inductor')
        try:
            run = torch.compile(upload_pair, backend=backend, fullgraph=True, dynamic=False)
            for i in range(3):
                scales[0] = .5 + i
                torch.cuda.current_stream().synchronize()
                actual = run(q, scales)
                assert torch.equal(actual.view(torch.int16), upload_pair(q, scales).view(torch.int16))
            stats = backend.stats()
            assert stats['dispatches'] == {'cpu_stages_cuda_stages@0': 3}, stats
            assert stats['folded_executions'] == 3 and not stats['fallbacks']
            assert stats['row_scale_kernel_launches'] == 3
            assert stats['row_scale_copy_calls'] == 6
            assert stats['typed_payload_bytes'] == 3 * (q.nbytes + scales.nbytes)
            for bad in [0., -1., float('inf'), float('nan')]:
                scales[0] = bad
                torch.cuda.current_stream().synchronize()
                torch.testing.assert_close(run(q, scales), upload_pair(q, scales), rtol=0, atol=0, equal_nan=True)
            assert backend.stats()['fallbacks'] == {'bind_error': 4}
        finally:
            backend.close()


@pytest.mark.gpu
def test_pending_producer_uses_original_pair(cuda_device):
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        q = torch.ones((4, 16), dtype=torch.int8, pin_memory=True)
        s = torch.ones(4, pin_memory=True)
        new = torch.full((4,), 3., device='cuda')
        backend = RelocBackend()
        try:
            run = torch.compile(upload_pair, backend=backend, fullgraph=True, dynamic=False)
            assert torch.all(run(q, s) == 1)
            stream.synchronize()
            torch.cuda._sleep(100_000_000)
            s.copy_(new, non_blocking=True)
            result = run(q, s)
            assert torch.all(result == 3)
            assert backend.stats()['fallbacks'] == {'row_scale_producer_pending': 1}
        finally:
            backend.close()


@pytest.mark.gpu
def test_failed_plan_preserves_original_pair(cuda_device, compiler, monkeypatch):
    from reloc_torch import UnsupportedRecipe

    def reject(recipe):
        raise UnsupportedRecipe("missing_artifact", "no typed plan")

    monkeypatch.setattr(compiler, 'compile', reject)
    backend = RelocBackend(compiler=compiler)
    try:
        q = torch.ones((3, 4), dtype=torch.int8, pin_memory=True)
        scales = torch.ones(3, pin_memory=True)
        gm = torch.fx.symbolic_trace(upload_pair)
        run = backend(gm, (q, scales))
        assert run.rewritten is gm and torch.equal(run(q, scales), upload_pair(q, scales))
        stats = backend.stats()
        assert stats['fold_failures'] == {'missing_artifact': 1}
        assert stats['folded_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_pageable_and_strided_scales_fallback(cuda_device):
    q = torch.ones((4, 8), dtype=torch.int8, pin_memory=True)
    s = torch.ones(4, pin_memory=True)
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(upload_pair), (q, s))
        for scales in (torch.ones(4), torch.ones(8, pin_memory=True)[::2]):
            torch.cuda.synchronize()
            assert torch.equal(run(q, scales), upload_pair(q, scales))
        stats = backend.stats()
        assert stats['fallbacks'] == {'row_scale_pageable': 1, 'row_scale_source': 1}
        assert not stats['folded_executions']
    finally:
        backend.close()


@pytest.mark.gpu
def test_blocking_pair_keeps_zero_point_and_order(cuda_device):
    def restore(q, s):
        return torch.mul(q.cuda().float(), s.cuda().unsqueeze(1)).half()

    q = torch.arange(-128, 128, dtype=torch.int8).view(8, 32)
    s = torch.linspace(.002, .125, 8)
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(restore), (q, s))
        torch.cuda.synchronize()
        assert torch.equal(run(q, s).view(torch.int16), restore(q, s).view(torch.int16))
        assert backend.stats()["dispatches"] == {"cpu_stages_cuda_stages@0": 1}
    finally:
        backend.close()


@pytest.mark.gpu
def test_scratch_headroom_and_budget(cuda_device):
    # With 12.5% growth and 256 KiB rounding the first wire buffer
    # would occupy the full 64 MiB, leaving no space for the scales.
    backend = RelocBackend()
    try:
        with torch.inference_mode():
            for rows in (14560, 16384):
                q = torch.ones((rows, 4096), dtype=torch.int8, pin_memory=True)
                s = torch.full((rows,), .5, pin_memory=True)
                run = backend(torch.fx.symbolic_trace(upload_pair), (q, s))
                torch.cuda.synchronize()
                actual = run(q, s)
                assert torch.all(actual == .5)
                del actual, q, s
            stats = backend.stats()
            assert stats['row_scale_kernel_launches'] == 1
            assert 0 < stats['row_scale_scratch_peak_bytes'] <= 64 << 20
            assert stats['fallbacks'] == {'row_scale_scratch': 1}
    finally:
        backend.close()
