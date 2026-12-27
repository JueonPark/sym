"""Direct H2D is ordered by the caller stream, including preceding D2H writes."""
from dataclasses import replace
import hashlib
import weakref

import pytest
import torch

import pyreloc
from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph, normalize_graph
from reloc_torch.mlir_emit import emit_mlir


def test_inventory_limits_nonblocking_candidates_to_direct_pinned_uploads(h2d_record):
    from reloc_torch import classify

    src = replace(h2d_record.source, pinned=True)
    pinned = replace(h2d_record, source=src, non_blocking=True)
    assert classify(pinned).candidate
    for other in (replace(pinned, source=h2d_record.source),
                  replace(pinned, source=pinned.destination, destination=src),
                  replace(pinned, destination=replace(pinned.destination, dtype='float16')),
                  replace(pinned, layout_history=('aten.transpose.int',))):
        assert not classify(other).candidate


def upload(x):
    return x.to('cuda:0', non_blocking=True)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.int8])
def test_plan_contract_and_corruption(compiler, dtype):
    # Fake capture proves layout, but cannot establish live pinning.
    gm = normalize_graph(torch.fx.symbolic_trace(upload), (torch.empty(3, 7, dtype=dtype),))
    report = import_graph(gm)
    candidate, = report.candidates
    recipe = candidate.recipe
    mlir = emit_mlir(recipe).encode()
    assert b'reloc.async_h2d %x' in mlir
    artifact = compiler.compile(recipe)
    assert artifact.program.shape == [3, 7]
    assert artifact.program.bytes == 21 * dtype.itemsize
    assert artifact.manifest['wire_version'] == 6
    from reloc_torch.async_h2d import admit
    plan = artifact.plan
    for bad in (plan[:-1], plan + b'x', plan[:12] + bytes(5) + plan[17:],
                plan[:-8] + bytes(8), plan[:-8] + (2**63 - 1).to_bytes(8, 'little')):
        with pytest.raises(pyreloc.DecodeError):
            pyreloc.load_async_h2d_plan(bad)
    for field in ('pinned', 'current_stream', 'retain_until_complete'):
        with pytest.raises(UnsupportedRecipe):
            admit(recipe, mlir, plan, dict(artifact.manifest, **{field: False}))
    with pytest.raises(UnsupportedRecipe):
        admit(recipe, mlir, plan, dict(artifact.manifest, input_sha256='0' * 64))
    # A different valid plan with the same byte count cannot be substituted.
    other = compiler.compile(replace(recipe, shape=(7, 3))).plan
    with pytest.raises(UnsupportedRecipe):
        admit(recipe, mlir, other, dict(artifact.manifest, plan_sha256=hashlib.sha256(other).hexdigest()))


@pytest.mark.parametrize('fn', [
    upload,
    lambda x: upload(x.t().contiguous()),
    lambda x: x.to('cuda:0', dtype=torch.float16, non_blocking=True),
    lambda x: upload(x[1:]),
])
def test_pageable_and_host_transforms_stay_original(fn):
    x = torch.ones(4, 8)
    gm = torch.fx.symbolic_trace(fn)
    assert not import_graph(gm, (x,)).candidates


@pytest.mark.gpu
def test_stream_producer_consumer_lifetime_and_reuse(cuda_device):
    stream = torch.cuda.Stream()
    backend = RelocBackend()
    with torch.inference_mode(), torch.cuda.stream(stream):
        x = torch.zeros(65536, pin_memory=True)
        try:
            run = backend(torch.fx.symbolic_trace(upload), (x,))
            assert 'reloc_torch.async_h2d' in run.rewritten.code
            assert torch.equal(run(x), torch.zeros_like(x, device='cuda'))
            # Warm the CPU and CUDA allocators before delaying this stream.
            scratch = [torch.empty_like(x, pin_memory=True) for _ in range(8)]
            del scratch
            producer = torch.full_like(x, 23, device='cuda')
            _ = producer + 1
            stream.synchronize()
            torch.cuda._sleep(100_000_000)
            pending = stream.record_event()
            x.copy_(producer, non_blocking=True)
            uploaded = run(x)
            assert not pending.query(), 'upload blocked the caller'
            result = uploaded + 1
            pointer, ref = x.data_ptr(), weakref.ref(x)
            del x
            assert ref() is None
            for _ in range(4):
                new = torch.empty(65536, pin_memory=True).fill_(-1)
                if not pending.query():
                    assert new.data_ptr() != pointer
            for i in range(24):
                new = torch.full((65536,), float(i), pin_memory=True)
                out = run(new)
                del new
                assert torch.all(out == i)
            assert torch.all(result == 24)
            stats = backend.stats()
            assert stats['folded_executions'] == stats['native_executions'] == 26
            assert stats['async_h2d_bytes'] == 26 * 65536 * 4
            assert not stats['fallbacks']
        finally:
            backend.close()


@pytest.mark.gpu
def test_dropped_input_storage_is_retained_until_completion(cuda_device):
    # A separate upload with no D2H producer ensures PyTorch's download
    # allocator cannot mask a missing source owner in the native submission.
    stream = torch.cuda.Stream()
    backend = RelocBackend()
    with torch.inference_mode(), torch.cuda.stream(stream):
        x = torch.full((4096,), 17., pin_memory=True)
        try:
            run = backend(torch.fx.symbolic_trace(upload), (x,))
            assert torch.all(run(x) == 17)
            host = weakref.ref(x.untyped_storage())
            torch.cuda._sleep(100_000_000)
            result = run(x)
            device = weakref.ref(result.untyped_storage())
            del x
            assert host() is not None
            consumed = result + 1
            del result
            assert device() is None
            overwrite = torch.zeros(4096, device='cuda')
            assert torch.all(consumed == 18) and torch.all(overwrite == 0)
        finally:
            backend.close()
        assert host() is None


@pytest.mark.gpu
def test_compiled_upload_and_original_fallback(cuda_device):
    def request(w, x):
        return torch.nn.functional.linear(x, w.cuda(non_blocking=True))

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        w = torch.randn(32, 16, pin_memory=True)
        x = torch.randn(2, 16, device='cuda')
        backend = RelocBackend(compute_backend='inductor')
        try:
            run = torch.compile(request, backend=backend, fullgraph=True, dynamic=False)
            for _ in range(3):
                w.normal_()
                torch.testing.assert_close(run(w, x), request(w, x))
            assert backend.stats()['dispatches'] == {'async_h2d': 3}
        finally:
            backend.close()
        backend = RelocBackend()
        try:
            gm = torch.fx.symbolic_trace(upload)
            run = backend(gm, (w,))
            pageable = torch.ones(w.shape)
            assert torch.equal(run(pageable), upload(pageable))
            assert backend.stats()['fallbacks'] == {'async_h2d_pageable': 1}
            # A direct FX caller may pass a tensor already on the target.
            # Its no-op .to() must preserve object identity.
            assert run(x) is x
            assert backend(gm, (pageable,)).rewritten is gm
            d2h = torch.fx.symbolic_trace(lambda t: t.to('cpu', non_blocking=True))
            assert backend(d2h, (x,)).rewritten is d2h
            assert not backend.stats()['folded_executions']
        finally:
            backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('reject', [True, False])
def test_rejected_artifact_keeps_transfer(cuda_device, compiler, monkeypatch, reject):
    compile_plan = compiler.compile

    def invalid(recipe):
        if reject:
            raise UnsupportedRecipe('unsupported', 'no async plan')
        return replace(compile_plan(recipe), plan=b'')

    monkeypatch.setattr(compiler, 'compile', invalid)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(4, 8, pin_memory=True)
        gm = torch.fx.symbolic_trace(upload)
        run = backend(gm, (x,))
        assert run.rewritten is gm and torch.equal(run(x), upload(x))
        assert backend.stats()['fold_failures'] == {('unsupported' if reject else 'invalid_artifact'): 1}
        assert not backend.stats()['folded_executions']
    finally:
        backend.close()


@pytest.mark.gpu
def test_submission_faults_do_not_replay(cuda_device):
    import os
    from pathlib import Path
    import subprocess
    import sys

    shim = Path(pyreloc.__file__).resolve().parent.parent / 'libtyped_dispatch_faults.so'
    env = dict(os.environ, LD_PRELOAD=str(shim), SYM_DISPATCH_FAULT_SHIM=str(shim))
    result = subprocess.run([sys.executable, __file__], env=env, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


def fault_scenario():
    """Inject failures after DMA submission in an isolated CUDA process."""
    import ctypes
    import gc
    import os

    shim = ctypes.CDLL(os.environ['SYM_DISPATCH_FAULT_SHIM'])
    for mode in (1, 2, 5):
        backend = RelocBackend()
        x = torch.ones(4096, pin_memory=True)
        run = backend(torch.fx.symbolic_trace(upload), (x,))
        assert torch.all(run(x) == 1)
        host = weakref.ref(x.untyped_storage())
        if mode == 5:
            run(x)
        shim.sym_dispatch_fault_mode(mode)
        try:
            with pytest.raises(RuntimeError):
                if mode == 5:
                    backend.close()  # cudaEventSynchronize fails
                else:
                    run(x)  # cudaEventRecord fails, mode 2 also fails to drain
        finally:
            shim.sym_dispatch_fault_mode(0)
            backend.close()
        assert not backend.stats()['fallbacks']
        del x
        gc.collect()
        assert (host() is not None) == (mode in (2, 5))
        torch.cuda.synchronize()


if __name__ == '__main__':
    fault_scenario()
