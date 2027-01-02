"""The logical cuts must preserve both addresses and observable tensor semantics."""
import copy

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import reloc_torch


def upload(x):
    return x.to('cuda:0', non_blocking=True)


def packed(x, empty, tail):
    parts = upload(x).transpose(1, 2).contiguous().unbind(0)
    a = torch.cat((empty, parts[0].unsqueeze(0)), 2)
    b = torch.cat((empty, parts[1].unsqueeze(0)), 2)
    return torch.cat((a, tail), 2), torch.cat((b, tail), 2)


def strided(x):
    y = upload(x)[1::2].T
    return torch.sin(y[:, :3]), torch.relu(y[:, 3:])


def capture(fn=packed, empty_dtype=torch.bfloat16):
    gm = torch.fx.symbolic_trace(fn)
    with FakeTensorMode():
        inputs = [torch.empty(2, 5, 3, 4, dtype=torch.bfloat16),
                  torch.empty(0, device='cuda:0', dtype=empty_dtype),
                  torch.empty(1, 3, 1, 4, device='cuda:0', dtype=torch.bfloat16)]
        for n, value in zip(gm.graph.nodes, inputs):
            if n.op == 'placeholder':
                n.meta['val'] = value
    return gm


@pytest.fixture
def lower():
    backend = reloc_torch.RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode():
            yield backend.consumer_partitions
    finally:
        backend.close()


class Reference:
    def __init__(self, plan, regions=None):
        self.parts = {p.name: p for p in plan.partitions}
        self.regions = regions or plan.regions
        self.calls = []

    def ready(self, sources, after):
        assert len(sources) == 1
        return sources

    def launch(self, name, x, after):
        self.calls.append(('launch', name))
        p = self.parts[name]
        return x.flatten()[p.begin:p.end].clone()

    def wait(self, name, ticket, after):
        self.calls.append(('wait', name))
        return ticket

    def compute(self, i, inputs, after):
        self.calls.append(('compute', i))
        return self.regions[i](*inputs)

    def release(self, name, storage, after):
        self.calls.append(('release', name))
        storage.fill_(float('nan'))

    def finish(self, output, after):
        return output


def replay(plan, variant, inputs, regions=None):
    graph = copy.deepcopy(variant.graph)
    graph.lint()
    assert not graph.eliminate_dead_code()
    effects = [n for n in graph.nodes if n.op == 'call_method']
    assert all(n.args[-1] is prev for prev, n in zip(effects, effects[1:]))
    ref = Reference(plan, regions)
    result = torch.fx.GraphModule({'schedule_driver': ref}, graph)(*inputs)
    return result, ref.calls


def test_private_packed_copies_become_views_inside_inductor_regions(lower):
    gm = capture()
    before = gm.code, str(gm.graph)
    plan = lower(gm)
    assert plan.rejection is None
    intact, serial, ahead = plan.variants
    assert intact.graph is gm.graph
    assert (gm.code, str(gm.graph)) == before
    assert plan.elided == ('contiguous', 'cat', 'cat_1')
    assert [(p.begin, p.end) for p in plan.partitions] == [(0, 60), (60, 120)]
    assert serial.peak_destination_bytes == 120 and ahead.peak_destination_bytes == 240
    assert len(plan.regions) == 2
    for region in plan.regions:
        targets = [n.target for n in region.graph.nodes]
        assert torch.as_strided in targets and targets.count(torch.cat) == 1
        assert 'contiguous' not in targets
    x = torch.arange(120, dtype=torch.bfloat16).reshape(2, 5, 3, 4)
    tail = torch.ones(1, 3, 1, 4, dtype=x.dtype)
    for variant in (serial, ahead):
        result, events = replay(plan, variant, (x, x.new_empty(0), tail))
        for i, out in enumerate(result):
            expected = torch.cat((x[i].transpose(0, 1).unsqueeze(0), tail), 2)
            torch.testing.assert_close(out, expected, rtol=0, atol=0, check_stride=True)
            assert not torch._C._is_alias_of(out, x) and not torch._C._is_alias_of(out, tail)
        a, b = [p.name for p in plan.partitions]
        first_compute = events.index(('compute', 0))
        assert (events.index(('launch', b)) < first_compute) == (variant is ahead)
        assert first_compute < events.index(('wait', b)) < events.index(('compute', 1))
        assert events.index(('release', a)) > first_compute


def test_strided_partitions_preserve_holes_and_layout(lower):
    x = torch.arange(104.).reshape(13, 8)
    gm = reloc_torch.normalize_graph(torch.fx.symbolic_trace(strided), (x,))
    plan = lower(gm)
    assert plan.rejection is None
    assert [p.reads[0].region.offset for p in plan.partitions] == [8, 56]
    assert sum(p.end - p.begin for p in plan.partitions) == x.numel()
    for variant in plan.variants[1:]:
        got, _ = replay(plan, variant, (x,))
        torch.testing.assert_close(got, (x[1:7:2].T.sin(), x[7:13:2].T.relu()), check_stride=True)


def test_grouped_reads_have_bounded_regions_and_stable_ids(lower):
    def many(x):
        pieces = upload(x).unbind(0)
        return tuple(torch.sin(pieces[i]) for i in range(19))

    x = torch.randn(19, 4)
    gm = reloc_torch.normalize_graph(torch.fx.symbolic_trace(many), (x,))
    plan = lower(gm)
    assert 1 < len(plan.regions) <= 8
    assert plan.partitions == lower(gm).partitions
    assert [r.region.offset for p in plan.partitions for r in p.reads] == list(range(0, 76, 4))
    got, _ = replay(plan, plan.variants[-1], (x,))
    torch.testing.assert_close(got, x.sin().unbind(0))


def reject(plan):
    assert plan.rejection
    assert len(plan.variants) == 1 and not plan.regions and not plan.elided


@pytest.mark.parametrize('fn', [
    lambda t: (torch.sin(t[0]), torch.relu(t[0])),
    lambda t: (torch.sin(t), torch.relu(t[1])),
    lambda t: (torch.sin(t[0]), t[1]),
    lambda t: (torch.sin(t[0]), torch.relu(t[1]), t.stride()),
    lambda t: (torch.sin(t[0]), torch.relu(t[1]), t.zero_()),
])
def test_shared_or_observable_copies_are_not_crossed(lower, fn):
    def f(x):
        return fn(upload(x).transpose(1, 2).contiguous())

    reject(lower(capture(f)))


def test_empty_promotion_blocks_elision(lower):
    reject(lower(capture(empty_dtype=torch.float32)))


def test_different_memory_format_and_pointwise_output_layout_are_observable(lower):
    def f(x):
        a = upload(x).transpose(1, 2).contiguous()
        return torch.sin(a[0]), torch.sin(a[1])

    reject(lower(capture(f)))


def opaque():
    raise AssertionError('compiler executed an unknown operation')


@pytest.mark.parametrize('target', [opaque, torch.cuda.synchronize, torch._dynamo.graph_break])
def test_unrelated_effect_survives_local_read_proof(lower, target):
    gm = capture()
    with gm.graph.inserting_before(next(n for n in gm.graph.nodes if n.name == 'cat_3')):
        gm.graph.call_function(target, ())
    reject(lower(gm))


def test_fresh_empty_factory_with_captured_metadata(lower):
    gm = capture()
    _, empty, *_ = gm.graph.nodes
    # Give each empty-input cat its own literal empty factory as in Dynamo.
    for user in list(empty.users):
        with gm.graph.inserting_before(user):
            new = gm.graph.call_function(torch.tensor, ([],), {'device': 'cuda:0', 'dtype': torch.bfloat16})
        new.meta['example_value'] = empty.meta['val']
        with new.meta['example_value'].fake_mode:
            user.meta['example_value'] = torch.empty(1, 3, 5, 4, device='cuda:0', dtype=torch.bfloat16)
        user.replace_input_with(empty, new)
    gm.graph.erase_node(empty)
    gm.recompile()
    plan = lower(gm)
    assert plan.rejection is None
    assert len(plan.elided) == 3


@pytest.mark.parametrize('change', ['escape', 'write', 'observer', 'dead_effect'])
def test_other_uses_fence_an_otherwise_valid_pair(lower, change):
    gm = capture()
    cat = next(n for n in gm.graph.nodes if n.name == 'cat')
    out = next(n for n in gm.graph.nodes if n.op == 'output')
    with gm.graph.inserting_before(out):
        if change == 'escape':
            out.args = ((*out.args[0], cat),)
        elif change == 'write':
            gm.graph.call_method('zero_', (cat,))
        elif change == 'observer':
            gm.graph.call_method('stride', (cat,))
        else:
            gm.graph.call_function(opaque, ())
    reject(lower(gm))


def test_whole_tensor_and_shared_ranges_decline_before_layout_rewrite(lower):
    def whole(x):
        a = upload(x)
        return torch.sin(a), torch.sin(a[1])

    def overlap(x):
        a = upload(x)
        return torch.sin(a[:, :4]), torch.sin(a[:, 2:])

    assert lower(capture(whole)).rejection == 'whole_tensor'
    assert lower(capture(overlap)).rejection == 'overlap_or_reordering'


@pytest.mark.gpu
def test_inductor_consumes_views_and_preserves_fresh_appends(cuda_device):
    from reloc_torch.compat import compile_inductor

    backend = reloc_torch.RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode():
            host = torch.randn(2, 5, 3, 4, dtype=torch.bfloat16, pin_memory=True)
            empty = torch.empty(0, device='cuda:0', dtype=host.dtype)
            tail = torch.randn(1, 3, 1, 4, device='cuda:0', dtype=host.dtype)
            gm = torch.fx.symbolic_trace(packed)
            inputs = (host, empty, tail)
            before = backend.stats()
            plan = backend.consumer_partitions(gm, inputs)
            assert plan.rejection is None
            assert before == backend.stats()
            compiled = [compile_inductor(copy.deepcopy(r), [host[0].flatten().cuda(), tail],
                                         {'triton.cudagraphs': False}) for r in plan.regions]
            for variant in plan.variants[1:]:
                gpu = host.cuda()
                result, _ = replay(plan, variant, (gpu, empty, tail), compiled)
                torch.testing.assert_close(result, gm(*inputs), rtol=0, atol=0, check_stride=True)
                for t in result:
                    assert not torch._C._is_alias_of(t, gpu)
                    assert not torch._C._is_alias_of(t, tail)
            assert before == backend.stats()
    finally:
        backend.close()


@pytest.mark.parametrize('transpose', [torch.ops.aten.numpy_T, torch.ops.aten.numpy_T.default])
def test_dynamo_matrix_transpose_preserves_stepped_views(lower, transpose):
    def fn(x):
        v = transpose(upload(x)[1::2])
        return torch.sin(v[:, :3]), torch.relu(v[:, 3:])

    x = torch.randn(13, 8)
    plan = lower(reloc_torch.normalize_graph(torch.fx.symbolic_trace(fn), (x,)))
    assert plan.rejection is None
    got, _ = replay(plan, plan.variants[2], (x,))
    torch.testing.assert_close(got, (x[1:7:2].T.sin(), x[7:13:2].T.relu()), check_stride=True)


def test_nonstandard_append_layout_stays_intact(lower):
    gm = capture()
    tail = next(n for n in gm.graph.nodes if n.name == 'tail')
    with tail.meta['val'].fake_mode:
        tail.meta['val'] = torch.empty(1, 3, 1, 4, device='cuda:0', dtype=torch.bfloat16,
                                       memory_format=torch.channels_last)
    reject(lower(gm))


def test_copy_elision_rejects_escaping_alias_alongside_valid_appends(lower):
    gm = capture()
    out = next(n for n in gm.graph.nodes if n.op == 'output')
    mat = next(n for n in gm.graph.nodes if n.name == 'contiguous')
    with gm.graph.inserting_before(out):
        alias = gm.graph.call_method('transpose', (mat, 1, 2))
    out.args = ((*out.args[0], alias),)
    assert lower(gm).rejection == 'escaping_output'


def test_intervening_compute_and_carried_results_are_preserved(lower):
    def fn(x, empty, tail):
        parts = upload(x).transpose(1, 2).contiguous().unbind(0)
        a = torch.cat((empty, parts[0].unsqueeze(0)), 2)
        b = torch.cat((empty, parts[1].unsqueeze(0)), 2)
        left = torch.sin(torch.cat((a, tail), 2))
        right = torch.relu(torch.cat((b, tail), 2))
        return left, left + right

    plan = lower(capture(fn))
    assert plan.rejection is None
    x = torch.randn(2, 5, 3, 4, dtype=torch.bfloat16)
    tail = x.new_ones(1, 3, 1, 4)
    got, _ = replay(plan, plan.variants[2], (x, x.new_empty(0), tail))
    a, b = torch.cat((x.transpose(1, 2), tail.expand(2, -1, -1, -1)), 2).split(1)
    torch.testing.assert_close(got, (a.sin(), a.sin() + b.relu()), check_stride=True)


def test_dont_confuse_a_user_input_with_a_partition_name(lower):
    def fn(partition_0):
        x = upload(partition_0).unbind(0)
        return torch.sin(x[0]), torch.sin(x[1])

    plan = lower(capture(fn))
    assert plan.rejection is None
    x = torch.randn(2, 5, 3, 4, dtype=torch.bfloat16)
    result, _ = replay(plan, plan.variants[1], (x,))
    torch.testing.assert_close(result, x.sin().unbind(0))
