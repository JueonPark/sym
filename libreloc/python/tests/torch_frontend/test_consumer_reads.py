"""Read regions are source addresses, never authorization to schedule."""
import itertools

import pytest
import torch

import reloc_torch


def upload(x):
    return x.to('cuda:0', non_blocking=True)


def capture(fn, *inputs):
    return reloc_torch.normalize_graph(torch.fx.symbolic_trace(fn), inputs)


def inspect(gm):
    report, = reloc_torch.analyze_consumer_reads(gm)
    return report


def addresses(read):
    spec = read.region
    return [spec.offset + sum(i * s for i, s in zip(index, spec.strides, strict=True))
            for index in itertools.product(*(range(d) for d in spec.shape))]


def test_strided_windows_recover_source_coordinates():
    def fn(x):
        y = upload(x)[1::2].T
        return torch.sin(y[:, :3]), torch.relu(y[:, 3:])

    x = torch.arange(104.).view(13, 8)
    gm = capture(fn, x)
    report = inspect(gm)
    assert not report.exclusions
    left, right = report.reads
    assert [r.consumer for r in report.reads] == ['sin', 'relu']
    assert report.first_required_read == 'sin' and report.last_use == 'relu'
    assert (left.region.offset, right.region.offset) == (8, 56)
    assert left.region.strides == right.region.strides == (1, 16)
    assert left.span == (8, 48) and right.span == (56, 96)
    for ref, read in zip((x[1:7:2].T, x[7:13:2].T), report.reads, strict=True):
        assert addresses(read) == ref.flatten().tolist()


def packed(x, empty):
    y = upload(x).transpose(1, 2).contiguous()
    pieces = y.unbind(0)
    a = torch.cat((empty, pieces[0].unsqueeze(0)), -2)
    b = torch.cat((empty, pieces[-1].unsqueeze(0)), -2)
    return torch.sin(a), torch.relu(b)


def packed_graph(dtype, other_shape):
    from torch._subclasses.fake_tensor import FakeTensorMode

    gm = torch.fx.symbolic_trace(packed)
    x, other, *_ = gm.graph.nodes
    with FakeTensorMode():
        x.meta['val'] = torch.empty(2, 5, 3, 4, dtype=dtype)
        other.meta['val'] = torch.empty(other_shape, device='cuda:0', dtype=dtype)
    return gm


def test_packed_copy_boundaries_are_preserved_before_conditional_reads():
    x = torch.arange(120.).view(2, 5, 3, 4)
    gm = packed_graph(torch.bfloat16, (0,))
    before = gm.code, str(gm.graph), [dict(n.meta) for n in gm.graph.nodes]
    report = inspect(gm)
    assert report == inspect(gm)
    assert before == (gm.code, str(gm.graph), [dict(n.meta) for n in gm.graph.nodes])
    assert not report.exclusions
    assert report.upload.source == 'x' and report.upload.upload == 'to'
    assert {'pinned', 'producer_ready', 'stable_until_complete'} <= set(report.upload.guards)
    assert report.first_required_read == 'contiguous'
    assert report.last_use == 'relu'
    assert [r.kind for r in report.reads] == ['contiguous', 'empty_cat', 'empty_cat', 'consumer', 'consumer']
    assert report.reads[0].span == (0, 120)
    for i, read in enumerate(report.reads[-2:]):
        assert read.copies == ('contiguous', report.reads[i+1].consumer)
        assert read.region.shape == (1, 3, 5, 4)
        assert read.region.dtype == 'bfloat16'
        assert addresses(read) == x[i].transpose(0, 1).flatten().tolist()


def test_multiple_overlapping_reads_and_escape_retain_all_users():
    def fn(x):
        y = upload(x).view(2, 6)
        a, b = y.narrow(1, 0, 4), y.narrow(1, 2, 4)
        return torch.sin(a), torch.relu(a), torch.sin(b), b

    report = inspect(capture(fn, torch.empty(3, 4)))
    first, again, other, escape = report.reads
    assert first.region == again.region
    assert other.region == escape.region
    assert set(addresses(first)) & set(addresses(other)) == {2, 3, 8, 9}
    assert escape.kind == 'escape'
    assert report.last_use == 'output'
    assert report.upload.reason == 'escaping_output'


def opaque(x):
    raise AssertionError('inspection ran an unknown operation')


def test_unknown_user_does_not_hide_another_consumer():
    gm = capture(lambda x: torch.sin(upload(x)), torch.empty(3, 4))
    node = next(n for n in gm.graph.nodes if n.name == 'to')
    with gm.graph.inserting_after(node):
        gm.graph.call_function(opaque, (node,))
    report = inspect(gm)
    assert report.exclusions[0].reason == 'unknown_effect'
    assert report.upload.barrier == 'opaque'
    assert report.reads[-1].consumer == 'sin'


def test_writing_view_is_a_barrier():
    def fn(x):
        y = upload(x)
        y.transpose(0, 1).zero_()
        return torch.sin(y)

    report = inspect(capture(fn, torch.empty(3, 4)))
    assert report.upload.reason == 'mutation'
    assert report.exclusions[0].reason == 'mutation'


def test_advanced_index_and_shared_sources_are_not_proved():
    x = torch.empty(3, 4)
    report = inspect(capture(lambda a, b: upload(a)[b], x, torch.tensor([1])))
    assert report.exclusions[0].reason == 'unsupported_indexing'
    shared = inspect(capture(lambda a, b: torch.sin(upload(a)), x, x.view_as(x)))
    assert shared.exclusions[0].reason == 'shared_source_storage'


def test_no_propagation_through_real_append():
    gm = packed_graph(torch.float32, (1, 3, 1, 4))
    report = inspect(gm)
    assert [r.consumer for r in report.reads] == ['contiguous', 'cat', 'cat_1']
    assert all(r.kind == 'consumer' for r in report.reads[1:])


def test_pageable_input_is_rejected():
    gm = torch.fx.symbolic_trace(lambda x: torch.sin(upload(x)))
    report, = reloc_torch.analyze_consumer_reads(gm, (torch.empty(3, 4),))
    assert report.upload.reason == 'async_h2d_pageable'
    assert not report.reads


def test_captured_empty_factory_metadata_survives_normalization():
    gm = packed_graph(torch.bfloat16, (0,))
    _, other, first, *_ = gm.graph.nodes
    # Dynamo records the empty CUDA tensor, but the FX importer deliberately
    # never evaluates factories. Keep that effect fence while tracing reads.
    with gm.graph.inserting_before(first):
        empty = gm.graph.call_function(torch.tensor, ([],), {'device': 'cuda:0', 'dtype': torch.bfloat16})
    empty.meta['example_value'] = other.meta['val']
    with empty.meta['example_value'].fake_mode:
        for cat in other.users:
            cat.meta['example_value'] = torch.empty(1, 3, 5, 4, device='cuda:0', dtype=torch.bfloat16)
    other.replace_all_uses_with(empty)
    gm.graph.erase_node(other)
    gm.recompile()
    report = inspect(gm)
    assert report.upload.barrier == 'tensor'
    assert [r.kind for r in report.reads[-4:]] == ['empty_cat', 'empty_cat', 'consumer', 'consumer']
    assert 'dtype_promotion' in report.reads[1].obligations
    assert report.reads[-1].copies == ('contiguous', 'cat_1')


def test_read_after_source_mutation_keeps_motion_fence():
    def fn(x):
        y = upload(x)
        x.transpose(0, 1).zero_()
        return torch.sin(y)

    report = inspect(capture(fn, torch.empty(3, 4)))
    assert report.upload.reason == 'mutation' and report.upload.barrier == 'zero_'
    assert report.reads[0].consumer == 'sin'


def test_duplicate_operands_are_preserved():
    def fn(x):
        y = upload(x)
        return torch.cat((y, y))

    report = inspect(capture(fn, torch.empty(3, 4)))
    assert [r.operand for r in report.reads] == ['to', 'to']


def test_escaping_unbind_is_conservative_for_all_pieces():
    gm = capture(lambda x: upload(x).unbind(0), torch.empty(2, 3, 4))
    report = inspect(gm)
    escape, = report.reads
    assert escape.kind == 'escape' and escape.span == (0, 24)
    assert report.upload.escapes


@pytest.mark.gpu
def test_inspection_preserves_live_dispatch_and_outputs(cuda_device):
    def fn(x):
        a = upload(x)
        return torch.cat((a, a)), torch.sin(a)

    gm = torch.fx.symbolic_trace(fn)
    inputs = (torch.randn(3, 4, pin_memory=True),)
    backend = reloc_torch.RelocBackend()
    try:
        with torch.inference_mode():
            run = backend(gm, inputs)
            expected = run(*inputs)
            before = backend.stats()
            report, = reloc_torch.analyze_consumer_reads(gm, inputs)
            assert len(report.reads) == 3 and not report.exclusions
            assert backend.stats() == before
            assert before['dispatches']['async_h2d'] == 1
            torch.testing.assert_close(run(*inputs), expected, rtol=0, atol=0, check_stride=True)
            assert backend.stats()['dispatches']['async_h2d'] == 2
    finally:
        backend.close()


def test_keyword_cat_keeps_each_read():
    def fn(x):
        a = upload(x)
        return torch.ops.aten.cat.default(tensors=[a, a])

    report = inspect(capture(fn, torch.empty(2, 3)))
    assert [r.kind for r in report.reads] == ['consumer', 'consumer']


def test_permute_and_projection_address_nonleading_axes():
    def fn(x):
        y = upload(x).permute(2, 0, 1).unbind(-1)[1].unsqueeze(-1)
        return torch.sin(y.squeeze(-1))

    x = torch.arange(60.).reshape(3, 4, 5)
    read, = inspect(capture(fn, x)).reads
    assert addresses(read) == x[:, 1, :].T.flatten().tolist()


def test_nondense_reshape_stays_at_an_unproved_boundary():
    gm = capture(lambda x: torch.sin(upload(x).transpose(0, 1).reshape(12)), torch.empty(3, 4))
    report = inspect(gm)
    assert report.exclusions[0].reason == 'unsupported_view'
    assert report.first_required_read == 'reshape'


def test_unrelated_opaque_effect_keeps_original_motion_fence():
    gm = capture(lambda x: torch.sin(upload(x)), torch.empty(3, 4))
    node = next(n for n in gm.graph.nodes if n.name == 'to')
    with gm.graph.inserting_after(node):
        gm.graph.call_function(opaque, ())
    report = inspect(gm)
    assert report.upload.reason == 'unknown_effect' and report.upload.barrier == 'opaque'
    assert report.reads[0].consumer == 'sin'
