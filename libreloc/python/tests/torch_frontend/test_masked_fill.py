"""Scalar masked_fill folds only on the host side of a blocking H2D."""
from dataclasses import replace
import hashlib

import pytest
import torch

import pyreloc
from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.masked_fill import admit_masked_fill
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.transport import _storage_view


def case(x, mask):
    return x.masked_fill(mask, -float('inf')).cuda()


def compile_case(compiler, x, mask, fn=case):
    report = import_graph(torch.fx.symbolic_trace(fn), (x, mask))
    assert not report.exclusions
    c, = report.candidates
    assert 'reloc.masked_fill %x, %m bits' in emit_mlir(c.recipe)
    return compiler.compile(c.recipe)


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
@pytest.mark.parametrize('shape,strides', [
    ((1,), [0, 0, 0]), ((5,), [0, 0, 1]), ((3, 1), [0, 1, 0]),
    ((2, 1, 5), [5, 0, 1]), ((2, 3, 5), [15, 5, 1])])
@pytest.mark.parametrize('value', [-0., -float('inf'), float('inf'), float('nan'), 1.00048828125001])
def test_live_mask(compiler, dtype, shape, strides, value):
    def fill(x, mask):
        return torch.masked_fill(input=x, mask=mask, value=value).to('cuda')

    x = torch.arange(30, dtype=dtype).view(2, 3, 5)
    x[0, 0, :3] = torch.tensor([float('inf'), -0., float('nan')])
    mask = torch.zeros(shape, dtype=torch.bool)
    a = compile_case(compiler, x, mask, fill)
    assert a.manifest['mask_strides'] == strides
    assert a.manifest['mask_device'] == 'cpu'
    for pattern in (False, True, None):
        if pattern is not None:
            mask.fill_(pattern)
        else:
            mask.flatten()[::2] = False
        expected = x.masked_fill(mask, value)
        program = a.program.bind(mask.numpy().tobytes())
        mask.logical_not_()
        out = torch.empty_like(x)
        req = pyreloc.prepare_dispatch(program, _storage_view(x, 'host', -1),
                                       _storage_view(out, 'host', -1), 'h2d')
        report = pyreloc.execute_dispatch(req, gather_threads=3)
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert report['host_kernel'] == 'masked_fill' and report['artifact_version'] == 4
        assert report['payload_bytes_transferred'] == x.nbytes
        assert report['parameter_bytes'] == mask.nbytes


@pytest.mark.parametrize('fn', [
    lambda x, m: x.masked_fill_(m, 1.).cuda(),
    lambda x, m: torch.ops.aten.masked_fill_.Scalar(x, m, 1.).cuda(),
])
def test_inplace_exclusion(fn):
    x, mask = torch.randn(2, 3), torch.ones(3, dtype=torch.bool)
    saved = x.clone()
    report = import_graph(torch.fx.symbolic_trace(fn), (x, mask))
    assert not report.candidates
    assert 'masked_fill_inplace' in {e.reason for e in report.exclusions}
    assert torch.equal(x, saved)


def test_reject_corruption(compiler):
    x, mask = torch.randn(2, 3), torch.tensor([False, True, False])
    a = compile_case(compiler, x, mask, lambda x, m: torch.ops.aten.masked_fill.Scalar(x, m, 0).cuda())
    mlir = emit_mlir(a.recipe).encode()
    for blob in (a.plan[:-1], a.plan + b'x', a.plan[:-8] + bytes(8)):
        with pytest.raises(pyreloc.DecodeError):
            pyreloc.load_masked_fill_plan(blob)
    for data in (b'', bytes(2), bytes(4)):
        with pytest.raises(pyreloc.BindError):
            a.program.bind(data)
    for changes in (dict(mask_device='cuda'), dict(mask_dtype='uint8'), dict(fill_bits=False),
                    dict(mask_strides=[1, 1]), dict(input_sha256='0' * 64), dict(plan_sha256='bad')):
        with pytest.raises(UnsupportedRecipe):
            admit_masked_fill(a.recipe, mlir, a.plan, dict(a.manifest, **changes))
    other = compiler.compile(replace(a.recipe, fill_bits=1)).plan
    with pytest.raises(UnsupportedRecipe):
        admit_masked_fill(a.recipe, mlir, other,
                          dict(a.manifest, plan_sha256=hashlib.sha256(other).hexdigest()))
    program = a.program.bind(bytes(3))
    view = _storage_view(x, 'host', -1)
    with pytest.raises(pyreloc.TransferError):
        pyreloc.prepare_dispatch(program, view, _storage_view(torch.empty(3, 2), 'host', -1), 'h2d')


def escape(x, m):
    y = x.masked_fill(m, 3.)
    return y.cuda(), y


def mutate(x, m):
    alias = m.view(-1)
    y = x.masked_fill(m, 3.)
    alias.logical_not_()
    return y.cuda()


@pytest.mark.parametrize('fn', [
    escape, mutate,
    lambda x, m: x.masked_fill(m, x.sum()).cuda(),
    lambda x, m: x.masked_fill(m, 65505.).cuda(),
    lambda x, m: x.masked_fill(m, 3.).cuda(non_blocking=True),
    lambda x, m: x.masked_fill(m, 3.).to('cuda', dtype=torch.float32),
])
def test_exclusions(fn):
    x, m = torch.randn(2, 3, dtype=torch.float16), torch.ones(3, dtype=torch.bool)
    assert not import_graph(torch.fx.symbolic_trace(fn), (x, m)).candidates


@pytest.mark.parametrize('mask', [
    torch.ones(4, dtype=torch.bool), torch.ones(1, 2, 3, dtype=torch.bool),
    torch.ones(2, 3, dtype=torch.uint8), torch.ones(3, 2, dtype=torch.bool).t(),
    torch.ones(4, dtype=torch.bool)[1:]])
def test_bad_mask(mask):
    assert not import_graph(torch.fx.symbolic_trace(case), (torch.randn(2, 3), mask)).candidates


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_caller_stream(cuda_device, dtype):
    x, m = torch.randn(256, 128, dtype=dtype), torch.rand(256, 1) < .3
    backend = RelocBackend(compute_backend='inductor', transfer_options={'pinning': 'pinned'})
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(case, backend=backend, dynamic=False, fullgraph=True)
            for _ in range(3):
                expected = case(x, m)
                result = run(x, m)
                torch.testing.assert_close(result, expected, check_stride=True, rtol=0, atol=0)
                result.zero_()
                torch.testing.assert_close(case(x, m), expected, rtol=0, atol=0)
                x.add_(1)
                m.logical_not_()
            stats = backend.stats()
            assert stats['replaced_regions'] == 1 and stats['folded_executions'] == 3
            assert stats['masked_fill_mask_bytes'] == 3 * m.nbytes
            assert stats['typed_payload_bytes'] == 3 * x.nbytes and not stats['fallbacks']
    finally:
        backend.close()


@pytest.mark.gpu
def test_fallback_and_resident(cuda_device, compiler):
    x, m = torch.randn(2, 3), torch.tensor([True, False, False])
    gm = torch.fx.symbolic_trace(case)
    backend = RelocBackend(compiler=compiler)
    try:
        run = backend(gm, (x, m))
        other = m[:1]
        torch.testing.assert_close(run(x, other), case(x, other))
        assert backend.stats()['fallbacks'] == {'masked_fill_mask': 1}
        inputs = x.cuda(), m.cuda()
        run = backend(gm, inputs)
        assert run.rewritten is gm
        torch.testing.assert_close(run(*inputs), case(*inputs))
        assert backend.stats()['folded_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejection(cuda_device, compiler, monkeypatch):
    def reject(recipe):
        raise UnsupportedRecipe('invalid_artifact', 'rejected masked fill')

    monkeypatch.setattr(compiler, 'compile', reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x, m = torch.randn(2, 3), torch.tensor([True, False, False])
        gm = torch.fx.symbolic_trace(case)
        run = backend(gm, (x, m))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x, m), case(x, m))
        assert backend.stats()['fold_failures'] == {'invalid_artifact': 1}
        assert backend.stats()['folded_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_global_mask_across_chunks(cuda_device, compiler):
    x, m = torch.randn(3, 7, 64), torch.rand(7, 1) < .5
    a = compile_case(compiler, x, m)
    out = torch.empty_like(x, device='cuda')
    with torch.cuda.stream(torch.cuda.Stream()):
        req = pyreloc.prepare_dispatch(a.program.bind(m.numpy().tobytes()),
                                       _storage_view(x, 'host', -1),
                                       _storage_view(out, 'cuda', out.device.index), 'h2d')
        report = pyreloc.execute_dispatch(
            req, caller_stream=torch.cuda.current_stream().cuda_stream,
            chunk_size=4 * x.size(-1) * x.element_size(), n_buffers=2,
            gather_threads=3, pinning='pinned', owners=(x, out))
        assert report['host_chunks'] == 6
        torch.testing.assert_close(out, case(x, m), rtol=0, atol=0)
