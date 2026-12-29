"""reloc_torch.fast: prepared programs, groups, KV swaps, pooled producers."""
import pytest
import torch
import pyreloc

from reloc_torch.fast import FastTransfers, FastWeights, KVCacheSwap, _load_native_views
from reloc_torch.recipe import Cast, IndexSelect, Recipe, TensorSpec, Transpose
from reloc_torch.symbolic import Const, Symbol, dense_strides


def spec(shape, dtype):
    return TensorSpec(shape, dense_strides(shape), Const(0), dtype)


def dlrm_recipe(tables=26, dim=64):
    t, b = Const(tables), Symbol('s1')
    source, destination = (t, b, Const(dim)), (b, t, Const(dim))
    return Recipe(spec(source, 'float32'), (Transpose((1, 0, 2)), Cast('float16', 'ieee_rne')),
                  spec(destination, 'float16'), 'h2d')


def gather_recipe(columns=128):
    n, k = Symbol('s0'), Symbol('k')
    return Recipe(spec((n, Const(columns)), 'float32'),
                  (IndexSelect(TensorSpec((k,), (Const(1),), Const(0), 'int64')), Cast('float16', 'ieee_rne')),
                  spec((k, Const(columns)), 'float16'), 'h2d')


@pytest.fixture
def fast(compiler, cuda_device):
    with FastTransfers(cuda_device, compiler=compiler, gather_threads=4) as owner:
        yield owner


@pytest.mark.gpu
@pytest.mark.parametrize('batch', [1, 7, 333, 2048])
def test_typed_program_matches_eager_and_rejects_other_signatures(fast, cuda_device, batch):
    source = torch.randn(26, batch, 64)
    source[0, 0, :4] = torch.tensor([-0., float('inf'), 2 ** -24, 65520.])
    program = fast.typed(dlrm_recipe(), source)
    assert program.selection['implementation'] == 'cpu_reference'
    expected = source.transpose(0, 1).contiguous().to(cuda_device, dtype=torch.float16)
    for pipeline in (True, False):
        out = program.execute(source, pipeline=pipeline)
        assert out.shape == (batch, 26, 64) and out.is_contiguous()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    source.neg_()
    assert torch.equal(program.execute(source).view(torch.int16),
                       source.transpose(0, 1).contiguous().to(cuda_device, dtype=torch.float16).view(torch.int16))
    with pytest.raises((ValueError, RuntimeError)):
        program.execute(torch.randn(26, batch + 1, 64))
    with pytest.raises((ValueError, RuntimeError)):
        program.execute(torch.randn(26, batch, 64).half())
    assert fast.stats()['dispatches']['cpu_reference'] == 3


@pytest.mark.gpu
def test_strided_runs_kernel_is_reported_for_rank_three_layouts(fast):
    program = fast.typed(dlrm_recipe(), torch.randn(26, 40, 64))
    program.execute(torch.randn(26, 40, 64))
    # The dispatch report of the last call is folded into stats; probe the
    # template's own selection of the host kernel through a direct request.
    request = pyreloc.prepare_dispatch_from_template(
        program.template, program.source_view(torch.randn(26, 40, 64)),
        program.output_view(torch.empty(40, 26, 64, dtype=torch.float16, device='cuda')))
    assert request.report['host_kernel'] == 'strided_runs'


@pytest.mark.gpu
@pytest.mark.parametrize('rows,count', [(1, 1), (9, 1), (1000, 777), (5000, 4096)])
def test_indexed_program_matches_eager_and_checks_indices(fast, cuda_device, rows, count):
    program = fast.indexed(gather_recipe())
    source = torch.randn(rows, 128)
    index = torch.randint(0, rows, (count,))
    out = program.execute(source, index)
    expected = source.index_select(0, index).to(cuda_device, dtype=torch.float16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    index[0] = rows
    with pytest.raises(Exception, match='index_out_of_range'):
        program.execute(source, index)
    index[0] = -1
    with pytest.raises(Exception, match='index_out_of_range'):
        program.execute(source, index)
    with pytest.raises(ValueError):
        program.execute(source, index[:1].to(torch.int16))


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [4, 8, 9, 18, 32, 64])
@pytest.mark.parametrize("pinning", ["pinned", "pageable"])
def test_indexed_auto_is_online_and_bounded(compiler, cuda_device, budget, pinning):
    source = torch.randn(311, 100)

    def replay(suffix):
        with FastTransfers(cuda_device, compiler=compiler, gather_threads=8, contexts=1,
                           pinning=pinning, max_scratch_bytes=budget << 20) as owner:
            program = owner.indexed(gather_recipe(100))
            choices = []
            for step, count in enumerate([7, 122177, 8192, 122177, suffix]):
                ids = (torch.arange(count) + step) % 311
                source.add_(1)
                out = torch.empty(count, 100, dtype=torch.float16, device=cuda_device) if step == 3 else None
                result = program.execute(source, ids, out=out, auto_schedule=True)
                assert torch.equal(result.cpu(), source.index_select(0, ids).half())
                d = program.last_schedule
                p = d["selected"]
                assert not p["exclusion"] and d["reason"] in ("minimum_cost", "incumbent_excluded")
                assert d["evidence"] == "heuristic" and d["decision_ns"] > 0
                assert p["chunks"] == d["actual_copies"] == d["host_chunks"]
                assert p["buffers"] == d["host_buffers"]
                assert p["chunk_bytes"] == d["host_chunk_bytes"]
                assert p["peak_live_bytes"] == d["peak_live_bytes"] <= budget << 20
                assert p["retained_bytes"] == d["retained_bytes"] <= budget << 20
                for field in ("peak_live_bytes", "retained_bytes"):
                    assert d[field.replace("_bytes", "_pinned_bytes")] == (d[field] if pinning == "pinned" else 0)
                choices.append((p, d["estimate_us"]))
            assert owner.stats()["logical_transfers"] == 5
            assert choices[0][0]["mode"] == "whole"
            # At 4 MiB two grown 2 MiB slots cannot coexist.
            if budget >= 8:
                assert choices[1][0]["chunks"] < 24
            assert choices[1][0]["buffers"] == (2 if pinning == "pinned" else 1)
            return choices[:-1]

    assert replay(32) == replay(132936)


@pytest.mark.gpu
def test_indexed_auto_respects_overrides_and_live_failure(compiler, cuda_device):
    source = torch.randn(12, 100)
    ids = torch.arange(10000) % 12
    with FastTransfers(cuda_device, compiler=compiler, contexts=1, chunk_size=701, n_buffers=1) as owner:
        program = owner.indexed(gather_recipe(100))
        program.execute(source, ids[:12])
        assert program.last_schedule is None
        program.execute(source, ids[:12], auto_schedule=True)
        assert program.last_schedule["reason"] == "explicit_chunk"
        assert program.last_schedule["host_chunks"] == 4
        assert program.last_schedule["host_buffers"] == 1
        program.execute(source, ids[:12], auto_schedule=True, pipeline=False)
        assert program.last_schedule["reason"] == "explicit_whole"
        assert program.last_schedule["actual_copies"] == 1
    with FastTransfers(cuda_device, compiler=compiler, contexts=1, max_scratch_bytes=1 << 20) as owner:
        program = owner.indexed(gather_recipe(100))
        out = program.execute(source, ids, auto_schedule=True)
        assert torch.equal(out.cpu(), source.index_select(0, ids).half())
        assert program.last_schedule["reason"] == "incumbent_excluded"
        assert program.last_schedule["host_buffers"] == 1
        before = owner.stats()["resources"]["copy_calls"]
        with pytest.raises(RuntimeError, match="live-byte limit"):
            program.execute(source, ids, pipeline=False, auto_schedule=True)
        assert owner.stats()["resources"]["copy_calls"] == before
        assert program.last_schedule is None


@pytest.mark.gpu
def test_indexed_auto_calibration_and_no_feasible_row(compiler, cuda_device, tmp_path):
    fixture = tmp_path / "cost.cal"
    fixture.write_text("# costmodel calibration v0\nindexed.pinned.submit_us 10000\n")
    calibration = pyreloc.load_calibration(str(fixture))
    x = torch.randn(11, 100)
    ids = torch.arange(60000) % 11
    with FastTransfers(cuda_device, compiler=compiler, contexts=1) as owner:
        program = owner.indexed(gather_recipe(100))
        with pytest.raises(ValueError, match="auto_schedule"):
            program.execute(x, ids, calibration=calibration)
        program.execute(x, ids, auto_schedule=True, calibration=calibration)
        assert program.last_schedule["evidence"] == "partial_calibration"
        assert program.last_schedule["host_chunks"] == 1
        program.execute(x, ids, auto_schedule=True)
        assert program.last_schedule["evidence"] == "heuristic"
        assert program.last_schedule["host_chunks"] > 1
    with FastTransfers(cuda_device, compiler=compiler, contexts=1, max_scratch_bytes=199) as owner:
        program = owner.indexed(gather_recipe(100))
        with pytest.raises(RuntimeError, match="live-byte limit"):
            program.execute(x, ids[:10], auto_schedule=True)
        assert owner.stats()["resources"]["copy_calls"] == 0
        assert not owner.stats()["resources"]["quarantined"]


def test_bind_indexed_from_pointer_matches_bytes_binding(compiler):
    compiled = compiler.compile(gather_recipe(8))
    index = torch.tensor([3, 0, 7, 7, 1])
    bindings = compiled.bind_values(torch.randn(8, 8), index)
    by_bytes = pyreloc.bind_indexed(compiled.decoded_plan, bindings, ('int64', [5], index.numpy().tobytes()))
    by_pointer = pyreloc.bind_indexed_from_pointer(compiled.decoded_plan, bindings, 'int64', [5],
                                                   index.data_ptr(), index.numel() * 8)
    assert by_pointer.indices == by_bytes.indices == [3, 0, 7, 7, 1]
    narrow = index.to(torch.int32)
    recipe32 = Recipe(spec((Symbol('s0'), Const(8)), 'float32'),
                      (IndexSelect(TensorSpec((Symbol('k'),), (Const(1),), Const(0), 'int32')),),
                      spec((Symbol('k'), Const(8)), 'float32'), 'h2d')
    compiled32 = compiler.compile(recipe32)
    narrow_bindings = compiled32.bind_values(torch.randn(8, 8), narrow)
    assert pyreloc.bind_indexed_from_pointer(compiled32.decoded_plan, narrow_bindings, 'int32', [5],
                                             narrow.data_ptr(), 20).indices == [3, 0, 7, 7, 1]
    bad = torch.tensor([3, 8])
    with pytest.raises(pyreloc.BindError, match='index_out_of_range'):
        pyreloc.bind_indexed_from_pointer(compiled.decoded_plan, compiled.bind_values(torch.randn(8, 8), bad),
                                          'int64', [2], bad.data_ptr(), 16)


@pytest.mark.gpu
@pytest.mark.parametrize('length', [1, 8, 33])
def test_kv_swap_round_trips_bit_exactly_with_pinned_views(fast, cuda_device, length):
    swap = KVCacheSwap(fast, 16, 64)
    caches = [torch.randn(16, length, 64, device=cuda_device) for _ in range(8)]
    caches[0][0, 0, 0] = -0.
    stored = swap.evict(caches)
    assert all(t.is_pinned() and t.shape == (length, 16, 64) and t.is_contiguous() for t in stored)
    for cache, host in zip(caches, stored):
        assert torch.equal(host.view(torch.int32), cache.transpose(0, 1).contiguous().cpu().view(torch.int32))
    restored = swap.restore(stored)
    torch.cuda.synchronize()
    for cache, back in zip(caches, restored):
        assert back.device == cache.device and back.shape == cache.shape and back.is_contiguous()
        assert torch.equal(back.view(torch.int32), cache.view(torch.int32))
    # Mixed shapes in one call fall back to per-item kernels but stay exact.
    mixed = caches[:3] + [torch.randn(16, length + 2, 64, device=cuda_device)]
    stored = swap.evict(mixed)
    for cache, host in zip(mixed, stored):
        assert torch.equal(host, cache.transpose(0, 1).contiguous().cpu())
    swap.drain()
    assert fast.stats()['dispatches']['layout_cuda'] == 8 + 8 + 4


@pytest.mark.gpu
def test_group_d2h_into_pageable_destination_and_fresh_outputs(fast, cuda_device):
    swap = KVCacheSwap(fast, 4, 8)
    cache = torch.randn(4, 5, 8, device=cuda_device)
    program = swap._program(swap._evict_recipe, cache)
    pageable = torch.empty(5, 4, 8)
    completion = fast.submit([(program, cache)], outputs=[pageable], device_layout=True, gather_threads=1)
    out, = completion.wait()
    assert out is pageable and not out.is_pinned()
    assert torch.equal(out, cache.transpose(0, 1).contiguous().cpu())
    first = fast.submit([(program, cache)], device_layout=False, gather_threads=1).wait()[0]
    second = fast.submit([(program, cache)], device_layout=True, gather_threads=1).wait()[0]
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, second)


@pytest.mark.gpu
@pytest.mark.parametrize('bags,dtype', [(1, 'float16'), (64, 'float16'), (513, 'float32'), (2048, 'float16')])
def test_pooled_producer_matches_embedding_bag_sum_bit_for_bit(fast, cuda_device, bags, dtype):
    generator = torch.Generator().manual_seed(bags)
    tables = [torch.randn(rows, 64, generator=generator) for rows in (10, 1000, 100_000)]
    bag = [torch.nn.EmbeddingBag.from_pretrained(t, freeze=True, mode='sum') for t in tables]
    indices, offsets = [], []
    for table in tables:
        counts = torch.randint(0, 5, (bags,), generator=generator)       # includes empty bags
        offsets.append(torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)[:-1]]))
        indices.append(torch.randint(0, table.shape[0], (int(counts.sum()),), generator=generator))
    program = fast.pooled(tables, dtype=dtype)
    out = program.execute(indices, offsets)
    expected = torch.stack([b(i, o) for b, i, o in zip(bag, indices, offsets)]).transpose(0, 1).contiguous()
    expected = expected.to(cuda_device, dtype=getattr(torch, dtype))
    assert out.shape == (bags, 3, 64)
    width = torch.int16 if dtype == 'float16' else torch.int32
    assert torch.equal(out.view(width), expected.view(width))
    bad = [i.clone() for i in indices]
    if bad[2].numel():
        bad[2][-1] = tables[2].shape[0]
        with pytest.raises(RuntimeError, match='index_out_of_range'):
            program.execute(bad, offsets)
    broken = [o.clone() for o in offsets]
    broken[1][0] = 1
    with pytest.raises(RuntimeError, match='nondecreasing|start at zero'):
        program.execute(indices, broken)


@pytest.mark.gpu
def test_asynchronous_producers_match_blocking_results(fast, cuda_device):
    generator = torch.Generator().manual_seed(3)
    source = torch.randn(4000, 128, generator=generator)
    index = torch.randint(0, 4000, (2500,), generator=generator)
    gather = fast.indexed(gather_recipe())
    completion = gather.submit(source, index)
    assert completion.report is None
    out, = completion.wait_stream()
    assert torch.equal(out, source.index_select(0, index).to(cuda_device, dtype=torch.float16))
    assert completion.done() and completion.report['items'][0]['host_pipeline'] in ('streamed', 'chunked', 'whole_single_chunk')
    tables = [torch.randn(300, 32, generator=generator) for _ in range(3)]
    offsets = [torch.arange(0, 2 * 50, 2) for _ in tables]
    indices = [torch.randint(0, 300, (100,), generator=generator) for _ in tables]
    pooled = fast.pooled(tables, dtype='float32')
    blocking = pooled.execute(indices, offsets)
    asynchronous, = pooled.submit(indices, offsets).wait_stream()
    torch.cuda.synchronize()
    assert torch.equal(blocking, asynchronous)
    expected = torch.stack([torch.nn.functional.embedding_bag(i, t, o, mode='sum') for t, i, o in
                            zip(tables, indices, offsets)]).transpose(0, 1).contiguous().to(cuda_device)
    assert torch.equal(blocking, expected)
    # The index operand is retained by the completion: mutating it after
    # submission must not change what was transferred.
    completion = gather.submit(source, index)
    frozen = source.index_select(0, index).to(cuda_device, dtype=torch.float16)
    index.fill_(0)
    out, = completion.wait()
    assert torch.equal(out, frozen)


@pytest.mark.gpu
def test_fast_weights_groups_and_prefetch_match_reference(fast, cuda_device):
    from reloc_torch import PreparedWireWeights
    generator = torch.Generator().manual_seed(7)
    pairs = []
    for rows, cols in ((64, 96), (96, 64), (33, 65)):
        weight = torch.randn(rows, cols, generator=generator)
        scale = (weight.abs().amax(dim=0) / 127).clamp_min(1e-6)
        pairs.append((torch.round(weight / scale).clamp(-127, 127).to(torch.int8), scale))
    with PreparedWireWeights(cuda_device, compiler=fast._compiler) as weights:
        for index, (q, s) in enumerate(pairs):
            weights.prepare(str(index), q, s)
        loader = FastWeights(fast, weights)
        outputs = loader.load_many(['0', '1', '2'])
        for (q, s), out in zip(pairs, outputs):
            assert torch.equal(out, (q.to(cuda_device).float() * s.to(cuda_device)).t().contiguous())
        seen = []
        with loader.prefetch([['0', '1'], ['2'], ['1', '0'], ['2', '2', '0']], slots=2) as window:
            for group in window:
                seen.append([t.clone() for t in group])
        assert [len(group) for group in seen] == [2, 1, 2, 3]
        q, s = pairs[2]
        assert torch.equal(seen[1][0], (q.to(cuda_device).float() * s.to(cuda_device)).t().contiguous())
        assert torch.equal(seen[3][0], seen[3][1])
    stats = fast.stats()
    assert stats['groups'] == 5 and stats['dispatches']['cpu_stages_cuda_stages@0'] == 11


@pytest.mark.gpu
def test_native_view_helper_agrees_with_python_descriptors(cuda_device):
    _native_views = _load_native_views()
    if _native_views is None:
        pytest.skip('built without RELOC_ENABLE_TORCH_EXT')
    from reloc_torch.transport import _storage_view
    base = torch.randn(3, 4, 5, device=cuda_device)
    view = base[1:, :, 2:]
    native = _native_views.view_from_tensor(view)
    python = _storage_view(view, 'cuda', view.device.index)
    for name in ('base', 'capacity_bytes', 'offset_bytes', 'extents', 'strides', 'element_size', 'kind', 'device'):
        assert getattr(native, name) == getattr(python, name), name
    host = torch.randn(2, 6).half()[:, 1:]
    native = _native_views.view_from_tensor(host)
    python = _storage_view(host, 'host', -1)
    assert (native.base, native.offset_bytes, native.extents, native.strides) == (
        python.base, python.offset_bytes, python.extents, python.strides)
    with pytest.raises(TypeError):
        _native_views.view_from_tensor([1, 2])


@pytest.mark.gpu
@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('entry', ['typed', 'typed_group', 'layout_group'])
@pytest.mark.parametrize('mismatch', ['shape', 'stride'])
def test_prepared_program_rejects_same_size_wrong_signature(fast, monkeypatch, native, entry, mismatch):
    import reloc_torch.fast as module
    if native and module._native_views is None:
        pytest.skip('built without RELOC_ENABLE_TORCH_EXT')
    if not native:
        monkeypatch.setattr(module, '_native_views', None)
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    ops = (Transpose((1, 0)),)
    dtype = 'float32'
    if entry != 'layout_group':
        ops += (Cast('float16', 'ieee_rne'),)
        dtype = 'float16'
    recipe = Recipe(spec((Const(2), Const(3)), 'float32'), ops,
                    spec((Const(3), Const(2)), dtype), 'h2d')
    program = fast.layout(recipe, source) if entry == 'layout_group' else fast.typed(recipe, source)
    wrong = source.reshape(3, 2) if mismatch == 'shape' else source.t().contiguous().t()
    with pytest.raises(ValueError, match='prepared program'):
        if entry == 'typed':
            program.execute(wrong)
        else:
            fast.submit([(program, wrong)]).wait()
    assert fast.stats()['logical_transfers'] == 0


@pytest.mark.gpu
@pytest.mark.parametrize('mixed', [False, True])
def test_wait_after_done_records_every_consumer_stream(fast, cuda_device, monkeypatch, mixed):
    source = torch.randn(26, 7, 64)
    program = fast.typed(dlrm_recipe(), source)
    items = [(program, source)]
    if mixed:
        swap = KVCacheSwap(fast, 4, 8)
        cache = torch.randn(4, 5, 8, device=cuda_device)
        items.append((swap._program(swap._evict_recipe, cache), cache))
    completion = fast.submit(items)
    torch.cuda.synchronize(cuda_device)
    assert completion.done()
    recorded = []
    record_stream = torch.Tensor.record_stream

    def record(tensor, stream):
        recorded.append((tensor, stream))
        return record_stream(tensor, stream)

    monkeypatch.setattr(torch.Tensor, 'record_stream', record)
    streams = [torch.cuda.Stream(device=cuda_device) for _ in range(2)]
    for stream in streams:
        with torch.cuda.stream(stream):
            output = completion.wait()[0]
            assert recorded and recorded[-1] == (output, stream)
            assert torch.equal(output, source.transpose(0, 1).to(cuda_device, dtype=torch.float16))
    assert len(recorded) == 2
    assert fast.stats()['groups'] == 1


@pytest.mark.parametrize('host', [False, True])
@pytest.mark.parametrize('polled', [False, True])
@pytest.mark.parametrize('method', ['wait', 'wait_stream'])
def test_completion_records_cuda_outputs_and_preserves_explicit_stream(monkeypatch, host, polled, method):
    from types import SimpleNamespace
    from threading import RLock
    from reloc_torch.fast import FastCompletion
    recorded, reports = [], []
    owner = SimpleNamespace(device=torch.device('cuda:0'), _record_group=reports.append, _retain=lambda c: None,
                            _check_process=lambda: None, _lock=RLock(), report_mode='eager', _eager_report_accesses=0)
    native = SimpleNamespace(query=lambda: True, wait=lambda: None, wait_stream=lambda stream: None)
    device_output = SimpleNamespace(is_cuda=True, record_stream=recorded.append)

    def unexpected_cpu_record(stream):
        pytest.fail('CPU outputs must not be registered with the CUDA allocator')

    outputs = [device_output]
    if host:
        outputs.append(SimpleNamespace(is_cuda=False, record_stream=unexpected_cpu_record))
    completion = FastCompletion(owner, native, outputs, SimpleNamespace(report={}), host)
    if polled:
        assert completion.done()
    streams = [SimpleNamespace(cuda_stream=i) for i in (1, 2)]
    for stream in streams:
        # An explicit consumer can differ from the current stream.
        current = stream if method == 'wait' else SimpleNamespace(cuda_stream=99)
        monkeypatch.setattr(torch.cuda, 'current_stream', lambda device, current=current: current)
        result = completion.wait() if method == 'wait' else completion.wait_stream(stream)
        assert result is outputs
    assert recorded == streams
    assert completion.done() and len(reports) == 1
