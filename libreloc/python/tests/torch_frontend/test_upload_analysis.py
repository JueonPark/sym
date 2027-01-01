"""Movement proofs are local to one FX graph and never authorize execution."""

import pytest
import torch

import reloc_torch


def upload(x):
    return x.to("cuda:0", non_blocking=True)


def pair(x, y):
    a = upload(x)
    p = torch.relu(a)
    b = upload(y)
    return p + b, torch.sin(b)


def join_pair(x, y):
    a = upload(x)
    p = torch.cat((a, a))
    return p, torch.sin(upload(y))


def capture(fn=pair):
    # As in the #402 tests, fake metadata leaves pinning for a live guard.
    gm = torch.fx.symbolic_trace(fn)
    return reloc_torch.normalize_graph(gm, (torch.empty(3, 7), torch.empty(3, 7)))


def test_second_upload_can_cross_compute_but_not_its_predecessor():
    gm = capture()
    before = gm.code, str(gm.graph), [dict(n.meta) for n in gm.graph.nodes]
    report = reloc_torch.analyze_uploads(gm)
    assert report.original_order == ('to', 'to_1')
    first, second = report.uploads
    assert first.reason == 'no_independent_compute'
    assert (second.source, second.upload) == ('y', 'to_1')
    assert second.earliest_before == 'relu'
    assert second.reason is None
    assert second.consumers == ('add', 'sin')
    assert second.first_consumer == 'add'
    assert second.last_use == 'sin'
    assert not second.escapes
    assert {'pinned', 'producer_ready', 'stable_until_complete'} <= set(second.guards)
    assert report == reloc_torch.analyze_uploads(gm)
    assert before == (gm.code, str(gm.graph), [dict(n.meta) for n in gm.graph.nodes])


def test_view_consumers_extend_lifetime_and_escaping_alias_is_retained():
    def f(x, y):
        a = torch.relu(upload(x))
        b = upload(y)
        v = b.transpose(0, 1)
        return a + b, torch.sin(v), v

    second = reloc_torch.analyze_uploads(capture(f)).uploads[1]
    assert second.aliases == ('transpose',)
    assert second.consumers == ('transpose', 'add', 'sin', 'output')
    assert second.last_use == 'output' and second.escapes
    assert second.earliest_before is None
    assert second.reason == 'escaping_output'


def test_write_through_source_view_prevents_early_read():
    def f(x, y):
        a = torch.relu(upload(x))
        y.transpose(0, 1).zero_()
        return a + upload(y)

    second = reloc_torch.analyze_uploads(capture(f)).uploads[1]
    assert second.reason == 'mutation'
    assert second.barrier == 'zero_'
    assert second.earliest_before is None


def opaque():
    raise AssertionError("analysis executed arbitrary Python")


@pytest.mark.parametrize('boundary, reason', [
    (opaque, 'unknown_effect'),
    (torch.cuda.synchronize, 'synchronization'),
    (torch._dynamo.graph_break, 'graph_break'),
])
def test_effects_cannot_be_crossed(boundary, reason):
    gm = capture()
    second = next(n for n in gm.graph.nodes if n.name == 'to_1')
    with gm.graph.inserting_before(second):
        barrier = gm.graph.call_function(boundary, ())
    row = reloc_torch.analyze_uploads(gm).uploads[1]
    assert row.reason == reason
    assert row.barrier == barrier.name
    assert row.earliest_before is None


def test_shared_input_storage_is_not_assumed_independent():
    x = torch.ones(3, 7)
    gm = reloc_torch.normalize_graph(torch.fx.symbolic_trace(pair), (x, x.view_as(x)))
    row = reloc_torch.analyze_uploads(gm).uploads[1]
    assert row.reason == 'shared_source_storage'
    assert row.earliest_before is None


def test_pageable_or_blocking_transfers_are_ineligible():
    inputs = (torch.ones(3, 7), torch.ones(3, 7))
    assert reloc_torch.analyze_uploads(torch.fx.symbolic_trace(pair), inputs).uploads[1].reason == 'async_h2d_pageable'
    gm = capture(lambda x, y: torch.relu(upload(x)) + y.to("cuda:0"))
    assert reloc_torch.analyze_uploads(gm).uploads[1].reason == 'blocking_transfer'


@pytest.mark.gpu
def test_inspection_preserves_execution_and_submission_counts(cuda_device):
    inputs = tuple(torch.ones(3, 7, pin_memory=True) for _ in range(2))
    gm = torch.fx.symbolic_trace(join_pair)
    backend = reloc_torch.RelocBackend()
    try:
        with torch.inference_mode():
            run = backend(gm, inputs)
            reference = run(*inputs)
            count = backend.stats()["dispatches"]["async_h2d"]
            assert count == 2
            assert reloc_torch.analyze_uploads(gm, inputs).uploads[1].reason is None
            assert backend.stats()["dispatches"]["async_h2d"] == count
            actual = run(*inputs)
            assert backend.stats()["dispatches"]["async_h2d"] == 2 * count
            for a, b in zip(actual, reference):
                assert torch.equal(a, b)
    finally:
        backend.close()


def test_advanced_indexing_may_synchronize():
    def f(x, y):
        a = torch.relu(upload(x))
        selected = a[y]
        return selected + upload(y)

    row = reloc_torch.analyze_uploads(capture(f)).uploads[1]
    assert row.earliest_before is None
    assert row.reason == 'unknown_effect'


def test_fresh_clone_ends_alias_lifetime():
    def f(x, y):
        a = torch.relu(upload(x))
        b = torch.clone(upload(y))
        return a + b, b

    row = reloc_torch.analyze_uploads(capture(f)).uploads[1]
    assert not row.escapes
    assert row.last_use == 'clone'
    assert row.earliest_before == 'relu'


def test_known_pure_compute_with_two_importable_uploads():
    gm = capture(join_pair)
    imported = reloc_torch.import_graph(gm)
    row = reloc_torch.analyze_uploads(gm).uploads[1]
    assert tuple(c.tail for c in imported.candidates) == ('to', 'to_1')
    assert row.earliest_before == 'cat'


@pytest.mark.gpu
def test_live_input_alias_overrides_distinct_fake_placeholders(cuda_device):
    gm = capture()
    x = torch.ones(3, 7, pin_memory=True)
    row = reloc_torch.analyze_uploads(gm, (x, x.view_as(x))).uploads[1]
    assert row.reason == 'shared_source_storage'
    assert row.earliest_before is None


def test_tensor_method_on_an_unknown_receiver_is_a_barrier():
    gm = capture()
    second = next(n for n in gm.graph.nodes if n.name == 'to_1')
    with gm.graph.inserting_before(second):
        obj = gm.graph.placeholder('unknown')
        gm.graph.call_method('relu', (obj,))
    row = reloc_torch.analyze_uploads(gm).uploads[1]
    assert row.reason == 'unknown_effect'
    assert row.earliest_before is None
