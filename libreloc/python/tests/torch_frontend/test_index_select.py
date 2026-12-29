"""CPU row indirection and its fused torch.compile H2D region."""
import pytest
import torch
import pyreloc

from reloc_torch import RelocBackend, compat, import_graph
from reloc_torch.index_select import bind_index_select, prepare_index_select_transfer
from reloc_torch.transport import _storage_view


SPELLINGS = [
    lambda x, i: torch.index_select(x, 0, i),
    lambda x, i: torch.index_select(input=x, dim=0, index=i),
    lambda x, i: x.index_select(0, i),
    lambda x, i: x.index_select(dim=-2, index=i),
    lambda x, i: torch.ops.aten.index_select.default(x, 0, i),
    lambda x, i: torch.ops.aten.index_select.default(self=x, dim=0, index=i),
]


def transfer(x, dtype=torch.float16):
    return x.to(device='cuda:0', dtype=dtype)


def indexed_artifact(compiler, shape, count, source_dtype='float32', dest_dtype='float32', index_dtype='int64'):
    from reloc_torch.recipe import Recipe, TensorSpec, IndexSelect, Cast
    from reloc_torch.symbolic import Const, Symbol, dense_strides
    shape = tuple(Const(d) for d in shape)
    selected = (Symbol('M') if count is None else Const(count), *shape[1:])
    source = TensorSpec(shape, dense_strides(shape), Const(0), source_dtype)
    index = TensorSpec(selected[:1], (Const(1),), Const(0), index_dtype)
    result = TensorSpec(selected, dense_strides(selected), Const(0), dest_dtype)
    ops = (IndexSelect(index),)
    if source_dtype != dest_dtype:
        ops += (Cast(dest_dtype, 'ieee_rne' if source_dtype == 'float32' else 'exact'),)
    return compiler.compile(Recipe(source, ops, result, 'h2d'))


def native_binding(compiler, x, index, dtype):
    artifact = indexed_artifact(compiler, x.shape, index.numel(), compat.dtype_name(x.dtype),
                                compat.dtype_name(dtype), compat.dtype_name(index.dtype))
    return pyreloc.bind_indexed(artifact.decoded_plan, {},
        (compat.dtype_name(index.dtype), list(index.shape), index.numpy().tobytes()))


@pytest.mark.gpu
@pytest.mark.parametrize('pinning', ['pinned', 'pageable'])
@pytest.mark.parametrize('budget', [4, 8, 9, 18, 32, 64])
def test_indexed_schedule_exclusions_match_cuda_allocations(compiler, cuda_device, budget, pinning):
    from reloc_torch import TransferResources
    # Two 4 MiB slots need 9 MiB after growth. At 4 MiB a single
    # unrounded slot fits. At 8 MiB the first allocation grows to 4.5 MiB.
    mib = 1 << 20
    capacity = pinning + '_bytes'
    x = torch.randn(311, 100)
    ids = torch.arange(122177) % 311
    view = _storage_view(x, 'host', -1)
    program = pyreloc.prepare_index_select_program(native_binding(compiler, x, ids, torch.float16), view)
    limit = budget * mib
    with TransferResources(max_typed_live_bytes=2 * limit, max_typed_retained_bytes=2 * limit,
                           max_typed_contexts=2, max_typed_contexts_per_device=2) as owner:
        def run(target=0, buffers=2, *, pipeline=True, fails=False):
            out = torch.empty((len(ids), 100), dtype=torch.float16, device=cuda_device)
            req = pyreloc.prepare_dispatch(program, view, _storage_view(out, 'cuda', out.device.index), 'h2d')
            kwargs = dict(resources=owner.native_typed, owners=(x, out), gather_threads=3, n_streams=2,
                          caller_stream=compat.cuda_stream_handle(out.device), pinning=pinning,
                          chunk_size=target, n_buffers=buffers, pipeline=pipeline, report_indexed_schedules=True)
            if fails:
                before = owner.stats()['typed']['copy_calls']
                with pytest.raises(pyreloc.TransferError, match='live-byte limit'):
                    pyreloc.execute_dispatch(req, **kwargs)
                assert req.report['indexed_schedules'][0]['exclusion'] == 'live_limit'
                assert not req.report['executed']
                assert owner.stats()['typed']['copy_calls'] == before
                assert not owner.stats()['typed']['quarantined']
                return
            report = pyreloc.execute_dispatch(req, **kwargs)
            assert torch.equal(out.cpu(), x.index_select(0, ids).half())
            current = report['indexed_schedules'][0]
            assert not current['exclusion']
            assert current['chunks'] == report['host_chunks']
            assert current['chunk_bytes'] == report['host_chunk_bytes']
            assert current['buffers'] == report['host_buffers']
            assert all(d['memory_kind'] == pinning for d in report['staging'])
            assert current[capacity] == sum(d['staging_capacity_bytes'] for d in report['staging'])
            assert current['pinned_bytes'] + current['pageable_bytes'] == current[capacity]
            assert current['reused_buffers'] == sum(d['reused'] for d in report['staging'])
            assert current['retained_bytes'] == owner.stats()['typed']['retained_bytes']
            return report['indexed_schedules']

        plans = run()
        assert plans[0]['chunks'] == 24
        ring = {p['buffers']: p for p in plans if p['target_bytes'] == 4 * mib and p['mode'] == 'chunked'}
        assert ring[2]['exclusion'] == ('live_limit' if budget < 9 else '')
        assert not ring[1]['exclusion']
        assert ring[1][capacity] == (4_194_200 if budget == 4 else 4_718_592)
        assert run(4 * mib, 1)[0][capacity] == ring[1][capacity]
        x.add_(1)
        assert run(4 * mib, 1)[0]['reused_buffers'] == 1
        result = run(4 * mib, fails=budget < 9)
        if budget >= 9:
            assert result[0][capacity] == 9 * mib
            assert result[0]['chunks'] == 6

        # Start the larger ring cold, then switch to whole on the same
        # context. Only the 64 MiB case can keep both sets of buffers.
        owner.clear()
        large, = (p for p in plans if p['mode'] == 'chunked' and p['target_bytes'] == 8 * mib
                  and p['buffers'] == 2)
        assert large['exclusion'] == ('live_limit' if budget < 17 else '')
        result = run(8 * mib, fails=budget < 17)
        if budget >= 18:
            assert result[0] == large
            assert large['chunks'] == 3
            assert large[capacity] == 18 * mib

        whole = run(pipeline=False, fails=limit < 24_435_400)
        if budget >= 32:
            assert whole[0]['chunks'] == 1
            assert whole[0][capacity] == 26 * mib + mib // 4
            kept = 18 * mib if budget == 64 else 0
            assert whole[0]['retained_bytes'] == whole[0][capacity] + kept


@pytest.mark.gpu
def test_indexed_schedule_rechecks_pinning_for_alternating_payloads(compiler, cuda_device):
    from reloc_torch import TransferResources
    x = torch.randn(71, 1024)
    view = _storage_view(x, 'host', -1)
    with TransferResources(max_typed_live_bytes=4 << 20, max_typed_retained_bytes=3 << 20) as owner:
        # The streamed control needs storage for the full wire. Auto pinning
        # applies to each requested slot, independently of the last request.
        for rows, pipeline, kind, reuse in [
            (1024, True, 'pinned', False),
            (512, False, 'pinned', True),
            (2048, True, 'pageable', False),
            (512, True, 'pinned', False),
            (32, True, 'pageable', False),
        ]:
            ids = torch.arange(rows) % 71
            bound = native_binding(compiler, x, ids, torch.float16)
            program = pyreloc.prepare_index_select_program(bound, view)
            out = torch.empty((rows, 1024), dtype=torch.float16, device=cuda_device)
            req = pyreloc.prepare_dispatch(program, view, _storage_view(out, 'cuda', out.device.index), 'h2d')
            report = pyreloc.execute_dispatch(
                req, resources=owner.native_typed, owners=(x, out), gather_threads=3, n_streams=2,
                caller_stream=compat.cuda_stream_handle(out.device), pinning='auto', min_pinned_bytes=1 << 20,
                pipeline=pipeline, report_indexed_schedules=True)
            p = report['indexed_schedules'][0]
            assert p['mode'] == ('streamed' if pipeline and rows > 32 else 'whole')
            assert p['threads'] == 3 and p['streams'] == p['buffers'] == 1
            assert not p['exclusion'] and p['chunks'] == report['host_chunks']
            staging, = report['staging']
            assert staging['memory_kind'] == kind
            assert p[kind + '_bytes'] == staging['staging_capacity_bytes'] >= out.numel() * 2
            assert p['reused_buffers'] == int(reuse)
            assert p['retained_bytes'] == owner.stats()['typed']['retained_bytes']
            assert torch.equal(out.cpu(), x.index_select(0, ids).half())


@pytest.mark.parametrize('select', SPELLINGS)
def test_import_spellings(select, compiler):
    x, index = torch.randn(8, 5), torch.tensor([7, 2, 7])
    gm = torch.fx.symbolic_trace(lambda x, i: transfer(select(x, i)))
    before = str(gm.graph)
    report = import_graph(gm, (x, index))
    assert not report.exclusions
    candidate, = report.candidates
    assert candidate.index == 'i'
    assert len(candidate.members) == 2
    compiled = compiler.compile(candidate.recipe)
    assert bind_index_select(compiled, x, index) == {}
    backend = RelocBackend(compiler=compiler)
    try:
        rewritten = backend(gm, (x, index))
        assert backend.stats()['replaced_regions'] == 1
        assert 'index_select_transfer' in str(rewritten.rewritten.graph)
        assert str(gm.graph) == before
    finally:
        backend.close()


@pytest.mark.parametrize('source_dtype,dest_dtype', [
    (torch.float32, torch.float16), (torch.float16, torch.float32),
    (torch.float32, torch.float32), (torch.float16, torch.float16),
    (torch.int8, torch.int8),
])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('shape', [(7,), (7, 129), (7, 3, 5)])
def test_native_row_order_repeats_casts_and_more_output_rows(compiler, source_dtype, dest_dtype, index_dtype, shape):
    x = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).to(source_dtype)
    index = torch.tensor([6, 0, 3, 6, 1, 5, 0, 4, 2], dtype=index_dtype)
    expected = x.index_select(0, index).to(dest_dtype)
    output = torch.empty_like(expected)
    source_view = _storage_view(x, 'host', -1)
    bound = native_binding(compiler, x, index, dest_dtype)
    program = pyreloc.prepare_index_select_program(bound, source_view)
    capability = pyreloc.query_capability(program, 'h2d', 'cuda')
    assert [row['implementation'] for row in capability['eligible']] == ['cpu_reference']
    request = pyreloc.prepare_dispatch(program, source_view, _storage_view(output, 'host', -1), 'h2d')
    report = pyreloc.execute_dispatch(request, gather_threads=3)
    assert 'indexed_schedules' not in report
    assert torch.equal(output, expected)
    assert report['source_bytes'] == x.numel() * x.element_size()
    assert report['payload_bytes_transferred'] == output.numel() * output.element_size()
    with pytest.raises(pyreloc.TransferError, match='already_executed'):
        pyreloc.execute_dispatch(request)


def test_native_cast_rounding_edges(compiler):
    x = torch.tensor([0., -0., 1., 1.00048828125, 65504., 65520.,
                      2**-24, 2**-25, float('inf'), -float('inf'), float('nan')]).reshape(1, -1)
    index = torch.tensor([0, 0])
    out = torch.empty(2, x.numel(), dtype=torch.float16)
    view = _storage_view(x, 'host', -1)
    program = pyreloc.prepare_index_select_program(native_binding(compiler, x, index, torch.float16), view)
    request = pyreloc.prepare_dispatch(program, view, _storage_view(out, 'host', -1), 'h2d')
    pyreloc.execute_dispatch(request)
    expected = x.index_select(0, index).half()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize('indices', [[-1], [8], []])
def test_native_bounds_checked_before_launch(compiler, indices):
    source = torch.zeros(8, 4)
    index = torch.tensor(indices, dtype=torch.int64)
    artifact = indexed_artifact(compiler, source.shape, None)
    with pytest.raises(pyreloc.BindError, match='index_out_of_range|extents must be >= 1'):
        pyreloc.bind_indexed(artifact.decoded_plan, {'M': len(indices)}, ('int64', [len(indices)], index.numpy().tobytes()))


def test_native_source_shape_and_capacity_rechecked(compiler):
    source = torch.zeros(8, 4)
    index = torch.tensor([7, 0])
    bound = native_binding(compiler, source, index, torch.float32)
    program = pyreloc.prepare_index_select_program(bound, _storage_view(source, 'host', -1))
    output = torch.empty(2, 4)
    with pytest.raises(pyreloc.TransferError, match='plan_mismatch'):
        pyreloc.prepare_dispatch(program, _storage_view(source.reshape(4, 8), 'host', -1),
                                 _storage_view(output, 'host', -1), 'h2d')
    bad = pyreloc.BufferView(base=source.data_ptr(), capacity_bytes=4, offset_bytes=0, extents=[8, 4],
                            strides=[4, 1], element_size=4, kind='host')
    with pytest.raises(pyreloc.TransferError, match='insufficient_capacity'):
        pyreloc.prepare_index_select_program(bound, bad)


def test_native_output_size_overflow_is_checked_without_reading_source(compiler):
    # A known count must fail during contract verification. Keep the native
    # overflow witness by binding the same count through a symbolic axis.
    with pytest.raises(RuntimeError, match='binding byte count overflows i64'):
        indexed_artifact(compiler, (1, 2**60), 3)
    artifact = indexed_artifact(compiler, (1, 2**60), None)
    with pytest.raises(pyreloc.BindError, match='overflow'):
        pyreloc.bind_indexed(artifact.decoded_plan, {'M': 3}, ('int64', [3], bytes(24)))


def test_empty_indices_and_standalone_selection_keep_torch():
    x, index = torch.ones(8, 4), torch.empty(0, dtype=torch.int64)
    report = import_graph(torch.fx.symbolic_trace(lambda x, i: transfer(x.index_select(0, i))), (x, index))
    assert not report.candidates
    assert 'empty_tensor' in {e.reason for e in report.exclusions}
    assert not import_graph(torch.fx.symbolic_trace(lambda x, i: x.index_select(0, i)), (x, index)).candidates


def test_direct_negative_view_source_guard(compiler):
    from reloc_torch.artifact import UnsupportedRecipe

    x, index = torch.ones(8, 4), torch.tensor([0, 1])
    candidate, = import_graph(torch.fx.symbolic_trace(lambda x, i: transfer(x.index_select(0, i))), (x, index)).candidates
    artifact = compiler.compile(candidate.recipe)
    with pytest.raises(UnsupportedRecipe, match='dense CPU source'):
        bind_index_select(artifact, torch._neg_view(x), index)


@pytest.mark.parametrize('function,reason', [
    (lambda x, i: transfer(x.index_select(1, i)), 'unsupported_index_select_dim'),
    (lambda x, i: transfer(x.t().index_select(0, i)), 'unsupported_index_select'),
    (lambda x, i: transfer(x.index_select(0, i).flatten()), 'unsupported_index_select'),
    (lambda x, i: transfer(torch.index_select(x, 0, i, out=x)), 'unrecognized_fx_target'),
    (lambda x, i: (transfer(x.index_select(0, i)), x.index_select(0, i)), None),
])
def test_unsupported_scopes(function, reason):
    # Separate selection calls are independent, not an escaping intermediate.
    report = import_graph(torch.fx.symbolic_trace(function), (torch.ones(8, 4), torch.tensor([0, 1])))
    if reason is None:
        assert report.candidates
    else:
        assert not report.candidates
        assert reason in {e.reason for e in report.exclusions}


def test_escaping_selection_and_index_mutation_rejected():
    def escaping(x, index):
        selected = x.index_select(0, index)
        return selected, transfer(selected)
    def mutated(x, index):
        selected = x.index_select(0, index)
        index.add_(1)
        return transfer(selected)
    for fn, reason in [(escaping, 'escaping_intermediate'), (mutated, 'unknown_side_effect')]:
        report = import_graph(torch.fx.symbolic_trace(fn), (torch.ones(8, 4), torch.tensor([0, 1])))
        assert not report.candidates
        assert reason in {e.reason for e in report.exclusions}


def test_symbolic_rows_and_width_bind_from_correct_operands(compiler):
    fn = lambda x, i: transfer(x.index_select(0, i))
    gm = compat.symbolic_capture(fn, torch.ones(8, 5), torch.tensor([0, 1, 0]))
    candidate, = import_graph(gm).candidates
    compiled = compiler.compile(candidate.recipe)
    for rows, width, selected in [(8, 5, 3), (12, 7, 19), (3, 11, 2)]:
        x, index = torch.ones(rows, width), torch.arange(selected) % rows
        bindings = bind_index_select(compiled, x, index)
        assert tuple(d.evaluate(bindings) for d in compiled.logical_destination.shape) == (selected, width)


def test_portable_recipe_preserves_selection_and_both_operand_guards(compiler, tmp_path):
    from reloc_torch import CompiledRecipe
    from reloc_torch.cache import artifact_key
    from reloc_torch.symbolic import GuardError
    artifact = indexed_artifact(compiler, (8, 5), None, dest_dtype='float16')
    path = tmp_path / 'indexed.reloc.json'
    artifact.save(path)
    loaded = CompiledRecipe.load(path)
    assert loaded.to_bytes() == artifact.to_bytes()
    assert loaded.indexed and loaded.wire_version == 2
    key = artifact_key(loaded.recipe, compiler_identity='test', runtime_capability='host')
    assert (key.wire_version, key.value_transform) == (2, 'indexed')
    assert [d.value for d in loaded.recipe.source.shape] == [8, 5]
    assert loaded.decoded_plan.metadata['source']['shape'] == [['const', 8], ['const', 5]]
    assert loaded.bind_values(torch.ones(8, 5), torch.tensor([0, 7, 0])) == {'M': 3}
    for x, index in [(torch.ones(9, 5), torch.tensor([0])),
                     (torch.ones(8, 5), torch.tensor([0], dtype=torch.int32))]:
        with pytest.raises(GuardError):
            loaded.bind_values(x, index)
    with pytest.raises(GuardError, match='index_operand_required'):
        loaded.bind_values(torch.ones(8, 5))


@pytest.mark.parametrize('change', ['axis_bool', 'source_shape', 'wire_shape', 'version'])
def test_portable_indexed_artifact_rejects_mismatched_contract(compiler, change):
    import base64
    import hashlib
    import json
    import struct
    from reloc_torch import CompiledRecipe

    artifact = indexed_artifact(compiler, (8, 5), 3, dest_dtype='float16')
    payload = json.loads(artifact.to_bytes())
    if change == 'axis_bool':
        payload['manifest']['index_select']['axis'] = False
    elif change == 'source_shape':
        payload['manifest']['logical_source']['shape'][0] = ['const', 9]
    elif change == 'version':
        payload['format_version'] = 2
    else:
        # Even a correctly rehashed blob must agree with the recipe/manifest.
        old = struct.pack('<IBq', 1, 1, 8)
        blob = artifact.plan_bytes.replace(old, struct.pack('<IBq', 1, 1, 9), 1)
        assert blob != artifact.plan_bytes
        payload['plan_base64'] = base64.b64encode(blob).decode()
        payload['manifest']['plan_sha256'] = hashlib.sha256(blob).hexdigest()
    with pytest.raises(RuntimeError):
        CompiledRecipe.from_bytes(json.dumps(payload).encode())


@pytest.fixture
def cuda():
    if not pyreloc.cuda_enabled or not torch.cuda.is_available():
        pytest.skip('CUDA runtime unavailable')


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_compile_dynamic_and_changing_indices(cuda, compiler, dtype):
    fn = lambda x, i: transfer(torch.index_select(x, 0, i), dtype)
    backend = RelocBackend(compiler=compiler)
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
    try:
        for rows, width, count in [(8, 5, 3), (12, 7, 19), (8, 5, 3)]:
            x = torch.randn(rows, width)
            # A strided vector and repeated rows are both legal indices.
            index = (torch.arange(count * 2) % rows)[::2]
            actual = compiled(x, index)
            expected = fn(x, index)
            assert torch.equal(actual, expected)
            assert actual.data_ptr() != expected.data_ptr()
        stats = backend.stats()
        assert stats['runtime_executions'] == 3
        assert not stats['fallbacks']
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('numpy_write', [False, True])
def test_prepared_index_mutation_rejected(cuda, compiler, numpy_write):
    x, index = torch.randn(8, 5), torch.tensor([0, 1, 0])
    candidate, = import_graph(torch.fx.symbolic_trace(lambda x, i: transfer(x.index_select(0, i))), (x, index)).candidates
    artifact = compiler.compile(candidate.recipe)
    request = prepare_index_select_transfer(artifact, x, index, 'cuda:0')
    if numpy_write:
        index.numpy()[0] = 3  # No Tensor version bump: recheck actual values.
    else:
        index[0] = 3
    with pytest.raises(RuntimeError, match='indices changed'):
        request.recheck()


@pytest.mark.gpu
def test_invalid_index_preserves_torch_error_and_does_not_launch(cuda, compiler):
    x, index = torch.randn(8, 5), torch.tensor([0, 1, 0])
    fn = lambda x, i: transfer(x.index_select(0, i))
    backend = RelocBackend(compiler=compiler)
    try:
        compiled = backend(torch.fx.symbolic_trace(fn), (x, index))
        with pytest.raises((IndexError, RuntimeError), match='out of|bounds'):
            compiled(x, torch.tensor([0, -1, 0]))
        assert backend.stats().get('runtime_executions', 0) == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_index_select_gradients_use_original_graph(cuda, compiler):
    x = torch.randn(8, 5, requires_grad=True)
    index = torch.tensor([0, 1, 0])
    fn = lambda x, i: transfer(x.index_select(0, i), torch.float32)
    backend = RelocBackend(compiler=compiler)
    try:
        compiled = backend(torch.fx.symbolic_trace(fn), (x, index))
        compiled(x, index).sum().backward()
        expected = torch.zeros_like(x)
        expected[0] = 2
        expected[1] = 1
        assert torch.equal(x.grad, expected)
        assert backend.stats()['replaced_regions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_negative_views_preserve_values(cuda, compiler):
    x, index = torch.randn(8, 5), torch.tensor([0, 1, 0])
    fn = lambda x, i: transfer(x.index_select(0, i))
    backend = RelocBackend(compiler=compiler)
    try:
        compiled = backend(torch.fx.symbolic_trace(fn), (x, index))
        negative = torch._neg_view(x)
        assert torch.equal(compiled(negative, index), fn(negative, index))
        indices = torch._neg_view(-index)
        assert torch.equal(compiled(x, indices), fn(x, indices))
        # Torch's Negative dispatch key resolves these views before entering
        # the custom op. Direct bridge calls are guarded separately above.
        assert backend.stats()['runtime_executions'] == 2
        assert not backend.stats()['fallbacks']
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('source_dtype,dest_dtype', [
    (torch.float32, torch.float16), (torch.float16, torch.float32),
    (torch.float32, torch.float32), (torch.float16, torch.float16),
    (torch.int8, torch.int8),
])
@pytest.mark.parametrize('index_dtype', [torch.int32, torch.int64])
def test_indexed_ring_preserves_rows_tails_and_fresh_values(compiler, cuda_device, source_dtype, dest_dtype, index_dtype):
    from reloc_torch import TransferResources, dispatch

    # Flattened inner dimensions, an odd row width, repeated/unsorted indices,
    # more selected than physical rows, and a partial final chunk.
    x = torch.arange(7 * 3 * 43).reshape(7, 3, 43).to(source_dtype)
    index = (torch.arange(23, dtype=index_dtype) * 3) % 7
    artifact = indexed_artifact(compiler, x.shape, None, compat.dtype_name(source_dtype),
                                compat.dtype_name(dest_dtype), compat.dtype_name(index_dtype))
    row_bytes = 129 * torch.empty((), dtype=dest_dtype).element_size()
    saved = []
    with TransferResources(max_typed_live_bytes=4 * 3 * row_bytes) as owner:
        for buffers in (1, 2, 4):
            for pipeline in (True, False):
                # Whole-buffer control needs a separate owner with a larger budget.
                with TransferResources() as whole:
                    request = prepare_index_select_transfer(artifact, x, index, cuda_device, threads=3)
                    result = dispatch.execute_typed_transfer(request, resources=owner if pipeline else whole,
                        n_buffers=buffers, chunk_size=3 * row_bytes, pinning='pinned', pipeline=pipeline)
                    expected = x.index_select(0, index).to(dest_dtype)
                    assert torch.equal(result.tensor.cpu(), expected)
                    assert result.report['host_pipeline'] == ('chunked' if pipeline else 'whole_disabled')
                    if pipeline:
                        assert result.report['host_chunks'] == 8
                        assert result.report['host_buffers'] == buffers
                    assert result.report['payload_bytes_transferred'] == expected.numel() * expected.element_size()
                    saved.append((result.tensor, expected))
                    x.neg_()
                    index.add_(1).remainder_(7)
        assert all(torch.equal(actual.cpu(), expected) for actual, expected in saved)
        assert owner.stats()['typed']['peak_live_bytes'] <= 4 * 3 * row_bytes


@pytest.mark.gpu
def test_indexed_ring_orders_stream_and_releases_inputs(compiler, cuda_device):
    import gc
    import weakref
    from reloc_torch import TransferResources, dispatch

    artifact = indexed_artifact(compiler, (1024, 129), None, dest_dtype='float16')
    stream = torch.cuda.Stream(device=cuda_device)
    with TransferResources(max_typed_live_bytes=32768) as owner:
        for step in range(3):
            x = torch.randn(1024, 129)
            index = torch.randint(1024, (2051 + step,))
            expected = x.index_select(0, index).half()
            request = prepare_index_select_transfer(artifact, x, index, cuda_device)
            with torch.cuda.stream(stream):
                torch.cuda._sleep(1_000_000)
                prior = torch.cuda.Event()
                prior.record()
                result = dispatch.execute_typed_transfer(request, resources=owner,
                    n_buffers=2, chunk_size=16384, pinning='pinned')
            assert prior.query()
            assert torch.equal(result.tensor.cpu(), expected)
            assert result.report['host_chunks'] > 2
            refs = weakref.ref(x), weakref.ref(index)
            del x, index, request
            gc.collect()
            assert all(ref() is None for ref in refs)
        assert owner.stats()['typed']['host_allocations'] == 2


def test_embedding_bag_pooling_is_not_indexed_selection():
    # Narrowing gathered inputs before a sum would silently change semantics.
    weights = torch.tensor([[2048.5], [-2048.]])
    indices, offsets = torch.tensor([0, 1]), torch.tensor([0])
    def pool(w, i, o):
        return torch.nn.functional.embedding_bag(i, w, o, mode='sum').to('cuda:0', dtype=torch.float16)
    report = import_graph(torch.fx.symbolic_trace(pool), (weights, indices, offsets))
    assert not any(candidate.index is not None for candidate in report.candidates)
    exact = torch.nn.functional.embedding_bag(indices, weights, offsets, mode='sum').half()
    early_cast = torch.nn.functional.embedding_bag(indices, weights.half(), offsets, mode='sum')
    assert exact.item() == .5 and early_cast.item() == 0
