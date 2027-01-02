"""Check the outer effect graph independently of the two compute graphs."""
import copy

import pytest
import torch

import reloc_torch


def upload(x):
    return x.to('cuda:0', non_blocking=True)


def join_pair(x, y):
    a = upload(x)
    p = torch.cat((a, a))
    return p, torch.sin(upload(y))


def multiple(x, y):
    a = upload(x)
    p = torch.cat((a, a))
    b = upload(y)
    return p, (torch.sin(b), torch.relu(b)), torch.sin(a)


def capture(fn):
    return reloc_torch.normalize_graph(torch.fx.symbolic_trace(fn),
                                       (torch.empty(3, 7), torch.empty(3, 7)))


@pytest.fixture
def lower():
    backend = reloc_torch.RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode():
            yield backend.prefetch_schedules
    finally:
        backend.close()


def test_variants_share_pure_regions_and_keep_original(lower):
    gm = capture(join_pair)
    code = gm.code
    plans = lower(gm)
    assert plans.rejection is None
    assert [v.plan_id for v in plans.variants] == [
        'upload.v1/intact', 'upload.v1/serial', 'upload.v1/lookahead']
    original, serial, ahead = plans.variants
    assert original.graph is gm.graph
    assert gm.code == code
    assert serial.streams == ('current', 'current')
    assert ahead.streams == ('current', 'copy')
    assert 'producer_ready' in plans.uploads[1].guards
    assert [c.tail for c in plans.transfers] == ['to', 'to_1']
    assert serial.peak_destination_bytes == 84
    assert ahead.peak_destination_bytes == 168
    assert serial.retained_source_bytes == ahead.retained_source_bytes == 168
    assert len(plans.regions) == 2
    for region in plans.regions:
        assert all(n.target != torch.ops.aten.to.device for n in region.graph.nodes)
    assert [str(v.graph) for v in plans.variants] == [str(v.graph) for v in lower(gm).variants]


class Driver:
    """Delayed completion. Only a wait produces a usable tensor."""

    def __init__(self, regions):
        self.regions = regions
        self.log = []

    def ready(self, sources, after):
        return sources

    def launch(self, name, source, after):
        self.log.append(('launch', name))
        return source

    def wait(self, name, ticket, after):
        self.log.append(('wait', name))
        return ticket.clone()

    def compute(self, index, args, after):
        self.log.append(('compute', index))
        return self.regions[index](*args)

    def release(self, name, value, after):
        self.log.append(('release', name))
        value.fill_(float('nan'))

    def finish(self, result, after):
        return result


@pytest.mark.parametrize('lookahead', [False, True])
def test_replay_retains_first_upload_through_late_use(lower, lookahead):
    plans = lower(capture(multiple))
    variant = plans.variants[1 + lookahead]
    driver = Driver(plans.regions)
    graph = copy.deepcopy(variant.graph)
    graph.lint()
    assert not graph.eliminate_dead_code()
    run = torch.fx.GraphModule({'schedule_driver': driver}, graph)
    a = torch.arange(21.).reshape(3, 7)
    b = a - 8
    torch.testing.assert_close(run(a, b), (torch.cat((a, a)), (b.sin(), b.relu()), a.sin()),
                               check_stride=True)
    events = [('launch', 'to_1'), ('compute', 0)]
    assert driver.log == [('launch', 'to'), ('wait', 'to'),
                          *(events if lookahead else reversed(events)),
                          ('wait', 'to_1'), ('compute', 1),
                          ('release', 'to'), ('release', 'to_1')]
    assert variant.peak_destination_bytes == 168


def test_effects_form_an_explicit_chain_and_wait_feeds_compute(lower):
    plans = lower(capture(join_pair))
    for variant in plans.variants[1:]:
        effects = [n for n in variant.graph.nodes if n.op == 'call_method']
        for prev, step in zip(effects, effects[1:]):
            assert step.args[-1] is prev
        launches = [n for n in effects if n.target == 'launch']
        assert [n.args[2].name for n in launches] == ['x', 'y']
        waits = [n for n in effects if n.target == 'wait']
        assert [n.args[2] for n in waits] == launches
        assert [n.args[2] for n in effects if n.target == 'compute'] == [(wait,) for wait in waits]
        assert effects[-1].target == 'finish'


@pytest.mark.parametrize('fn, reason', [
    (lambda x, y: upload(x).unbind(0), 'upload_count'),
    (lambda x, y: torch.relu(upload(x)) + upload(y), 'import_rejected'),
    (lambda x, y: torch.sin(upload(x) + upload(y)), 'no_independent_compute'),
    (lambda x, y: (torch.sin(upload(x)), upload(y)), 'escaping_output'),
    (lambda x, y: (torch.sin(upload(x)), torch.sin(upload(x))), 'shared_source_storage'),
])
def test_unproved_motion_only_keeps_original(lower, fn, reason):
    gm = capture(fn)
    plans = lower(gm)
    assert plans.rejection == reason
    intact, = plans.variants
    assert intact.graph is gm.graph
    assert not plans.regions


def test_intervening_write_fences_both_variants(lower):
    def write(x, y):
        p = torch.sin(upload(x))
        y.zero_()
        return p, torch.sin(upload(y))

    assert lower(capture(write)).rejection == 'mutation'


def test_guard_both_sources_before_first_effect(lower):
    for variant in lower(capture(join_pair)).variants[1:]:
        effects = [n for n in variant.graph.nodes if n.op == 'call_method']
        ready, launch = effects[:2]
        assert ready.target == 'ready'
        assert [arg.name for arg in ready.args[1]] == ['x', 'y']
        assert launch.args[-1] is ready


def test_region_output_is_forwarded_to_later_consumer(lower):
    def dependent(x, y):
        a = upload(x)
        p = torch.cat((a, a))
        b = upload(y)
        # CPU-only PyTorch cannot evaluate Python slicing on fake CUDA
        # tensors. narrow normalizes to the equivalent ATen slice.
        return p, torch.sin(b) + p.narrow(0, 0, 3)

    plans = lower(capture(dependent))
    assert plans.rejection is None
    driver = Driver(plans.regions)
    run = torch.fx.GraphModule({'schedule_driver': driver}, plans.variants[2].graph)
    a, b = torch.rand(3, 7), torch.rand(3, 7)
    torch.testing.assert_close(run(a, b), (torch.cat((a, a)), b.sin() + a))


def test_unused_or_unrelated_root_cannot_enter_a_pure_region(lower):
    def extra(x, y, z):
        p = torch.cat((upload(x),) * 2)
        return p, torch.sin(upload(y)), z.transpose(0, 1)

    gm = reloc_torch.normalize_graph(torch.fx.symbolic_trace(extra),
                                     tuple(torch.empty(3, 7) for _ in range(3)))
    assert lower(gm).rejection == 'unsupported_inputs'


@pytest.mark.gpu
def test_inductor_replay_has_exactly_one_launch_and_wait_per_site(cuda_device):
    from reloc_torch.compat import compile_inductor

    inputs = tuple(torch.randn(3, 7, pin_memory=True) for _ in range(2))
    backend = reloc_torch.RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode():
            gm = torch.fx.symbolic_trace(join_pair)
            before = backend.stats()
            plans = backend.prefetch_schedules(gm, inputs)
            assert before == backend.stats()
            device_inputs = [x.cuda() for x in inputs]
            compiled = [compile_inductor(copy.deepcopy(region), [x], {'triton.cudagraphs': False})
                        for region, x in zip(plans.regions, device_inputs, strict=True)]
            for variant in plans.variants[1:]:
                driver = Driver(compiled)
                run = torch.fx.GraphModule({'schedule_driver': driver}, copy.deepcopy(variant.graph))
                for _ in range(2):
                    driver.log.clear()
                    torch.testing.assert_close(run(*device_inputs), gm(*inputs), check_stride=True)
                    for effect in ('launch', 'wait', 'release'):
                        assert [name for op, name in driver.log if op == effect] == ['to', 'to_1']
            assert before == backend.stats()
    finally:
        backend.close()
