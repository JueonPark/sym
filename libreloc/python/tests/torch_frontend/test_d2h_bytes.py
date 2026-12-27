"""Blocking D2H byte conversion moves across an ordered FP32 pipeline."""
import hashlib

import pytest
import torch

from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir


def host(x):
    return (x.cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)


def device(x):
    return (x.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu()


def scaled(x):
    return torch.round(torch.clamp(x.cpu().float(), min=0., max=1.) * 127.).to(dtype=torch.uint8)


def capture(fn):
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        x = torch.empty((2, 17), dtype=torch.float16, device='cuda:0')
    gm = torch.fx.symbolic_trace(fn)
    next(iter(gm.graph.nodes)).meta['val'] = x
    return import_graph(gm)


@pytest.mark.parametrize('fn,original,scale', [(host, 0, 255), (device, 5, 255), (scaled, 0, 127)])
def test_order_and_splits(compiler, fn, original, scale):
    r = capture(fn)
    assert not r.exclusions
    c, = r.candidates
    assert len(c.members) == 6
    assert c.recipe.original_cut == original and c.recipe.scale == scale
    a = compiler.compile(c.recipe)
    assert a.cuts == tuple(range(6))
    assert a.manifest['stages'] == ['widen_f32', 'clamp_unit', 'scale', 'round_even', 'to_uint8']
    from reloc_torch.d2h import D2HPolicy, choose, admit
    best, rows = choose(a, D2HPolicy(), triton=True)
    assert best['wire_dtype'] == 'uint8' and best['implementation'] == 'triton_pack'
    assert {r['wire_dtype'] for r in rows} == {'float16', 'float32', 'uint8'}
    best, rows = choose(a, D2HPolicy(max_device_bytes=33, max_pinned_bytes=0), triton=True)
    assert best['cut'] == 0 and best['expected_bytes'] == 68
    assert any(r['reason'] == 'device_scratch' for r in rows)
    assert any(r['reason'] == 'pinned_budget' for r in rows)
    _, rows = choose(a, D2HPolicy(), triton=False)
    assert any(r['reason'] == 'triton_unavailable' for r in rows)
    for bad in (a.plan[:-1], a.plan + b'?', a.plan[:12] + bytes(4) + a.plan[16:]):
        with pytest.raises(UnsupportedRecipe):
            admit(c.recipe, emit_mlir(c.recipe).encode(), bad,
                  dict(a.manifest, plan_sha256=hashlib.sha256(bad).hexdigest()))


def escapes(x):
    y = x.cpu()
    return y, (y.float().clamp(0, 1) * 255).round().to(torch.uint8)


@pytest.mark.parametrize('fn', [
    escapes,
    lambda x: x.cpu().float().clamp(0, 1) * 255,
    lambda x: (x.cpu().float().clamp(0, 1) * 256).round().to(torch.uint8),
    lambda x: (x.cpu().float().clamp(0, 1) * 255).to(torch.uint8),
    lambda x: (x.cpu().float().clamp(-1, 1) * 255).round().to(torch.uint8),
    lambda x: (x.to('cpu', non_blocking=True).float().clamp(0, 1) * 255).round().to(torch.uint8),
])
def test_no_partial_download(fn):
    report = capture(fn)
    assert not report.candidates and report.exclusions


@pytest.mark.gpu
@pytest.mark.parametrize('fn', [host, device, scaled])
@pytest.mark.parametrize('cut', [None, 0, 1, 2, 3, 4, 5])
def test_all_patterns(cuda_device, fn, cut):
    from reloc_torch.d2h import D2HPolicy
    backend = RelocBackend(d2h_policy=D2HPolicy(force_cut=cut))
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.arange(65536, dtype=torch.int32, device='cuda').short().view(torch.float16)
            x = x.reshape((4, 16, 1024) if fn is scaled else (256, 256))
            gm = torch.fx.symbolic_trace(fn)
            run = backend(gm, (x,))
            first = run(x)
            expected = fn(x)
            x.zero_()
            second = run(x)
            assert torch.equal(first, expected) and torch.equal(second, fn(x))
            assert first.dtype == torch.uint8 and first.stride() == expected.stride()
            assert first.data_ptr() != second.data_ptr() and not first.is_pinned()
            stats = backend.stats()
            row = stats['d2h_bytes']['selected']
            assert row['cut'] == (5 if cut is None else cut)
            assert stats['d2h_bytes']['observed_bytes'] == 2 * row['expected_bytes']
            assert stats['folded_executions'] == 2 and not stats['fallbacks']
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('fn', [host, device])
def test_compile_and_budget(cuda_device, fn):
    from reloc_torch import D2HPolicy

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(65536, dtype=torch.int32, device='cuda').short().view(torch.float16)
        for policy, cut in [(D2HPolicy(), 5), (D2HPolicy(max_device_bytes=0), 0),
                            (D2HPolicy(force_cut=1, max_pinned_bytes=1 << 20), 1),
                            (D2HPolicy(force_cut=5, allow_triton=False), 5)]:
            torch._dynamo.reset()
            backend = RelocBackend(compute_backend='inductor', prepared_execution=True, d2h_policy=policy)
            try:
                run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
                out = run(x)
                assert torch.equal(out, fn(x)) and not out.is_pinned()
                stats = backend.stats()
                assert stats['plan_compiles'] == stats['folded_executions'] == 1
                row = stats['d2h_bytes']['selected']
                assert row['cut'] == cut
                assert row['pinned_bytes'] == (x.numel() * 4 if cut == 1 else 0)
                assert stats['native_executions'] == 0 and not stats['fallbacks']
            finally:
                backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('fn', [escapes, lambda x: x.cpu().float().clamp(0, 1) * 255])
def test_original_retained(cuda_device, fn):
    x = torch.randn(8, 17, device='cuda', dtype=torch.float16)
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), fn(x), check_stride=True, atol=0, rtol=0)
        assert backend.stats()['folded_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_no_legal_forced_choice_and_rejected_artifact(cuda_device, compiler, monkeypatch):
    from reloc_torch import D2HPolicy

    def reject(recipe):
        raise UnsupportedRecipe('invalid_artifact', 'D2H plan rejected')

    x = torch.randn(64, device='cuda', dtype=torch.float16)
    for budget in (True, False):
        if not budget:
            monkeypatch.setattr(compiler, 'compile', reject)
        policy = D2HPolicy(force_cut=5, max_device_bytes=0) if budget else D2HPolicy()
        backend = RelocBackend(compiler=compiler, d2h_policy=policy)
        try:
            gm = torch.fx.symbolic_trace(host)
            run = backend(gm, (x,))
            assert run.rewritten is gm and torch.equal(run(x), host(x))
            stats = backend.stats()
            assert stats['folded_executions'] == 0
            assert stats['exclusions']['d2h_budget' if budget else 'invalid_artifact'] == 1
        finally:
            backend.close()


def test_respects_transfer_pinning_policy(compiler):
    from reloc_torch.d2h import D2HPolicy, choose

    a = compiler.compile(capture(host).candidates[0].recipe)
    best, _ = choose(a, D2HPolicy(force_cut=1, max_pinned_bytes=4096), triton=True,
                     pinning='pageable')
    assert best['pinned_bytes'] == 0
    best, _ = choose(a, D2HPolicy(max_pinned_bytes=4096), triton=True, pinning='pinned')
    assert best['pinned_bytes'] == 34
    best, _ = choose(a, D2HPolicy(max_pinned_bytes=0), triton=True, pinning='pinned')
    assert best is None


@pytest.mark.gpu
def test_pinned_wire_and_live_singleton_stride(cuda_device):
    from reloc_torch import D2HPolicy

    backend = RelocBackend(d2h_policy=D2HPolicy(max_pinned_bytes=1024, force_cut=5),
                           transfer_options={'pinning': 'pinned'})
    try:
        x = torch.rand((2, 1, 17), device='cuda', dtype=torch.float16)
        run = backend(torch.fx.symbolic_trace(host), (x,))
        result = run(x)
        assert torch.equal(result, host(x)) and not result.is_pinned()
        assert backend.stats()['d2h_bytes']['selected']['pinned_bytes'] == x.numel()
        other = x.as_strided(x.shape, (17, 1, 1))
        torch.testing.assert_close(run(other), host(other), check_stride=True)
        assert backend.stats()['fallbacks'] == {'source_layout': 1}
    finally:
        backend.close()
