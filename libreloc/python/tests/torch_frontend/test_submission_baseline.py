"""Exercise the #457 diagnostics on real bindings, including cleanup on errors."""
import pytest
import torch


def test_probe_tracks_views_and_restores_constructors_after_failure():
    from bench.issue457.probe import count_work
    from reloc_torch.transport import _storage_view

    src = torch.ones(8)
    with pytest.raises(RuntimeError, match='interrupted'):
        with count_work() as counts:
            _storage_view(src, 'host', -1)
            raise RuntimeError('interrupted')
    _storage_view(src, 'host', -1)
    assert counts['full_views'] == counts['crossings'] == 1


def test_binding_is_counted_separately_from_export(compiler):
    from bench.issue457.probe import count_work
    from reloc_torch import PreparedWireWeights

    with PreparedWireWeights(compiler=compiler, pin_memory=False) as weights:
        with count_work() as bind:
            weights.prepare('w', torch.ones(4, 2, dtype=torch.int8), torch.ones(2))
        with count_work() as export:
            weights.fast_entries(['w'])
    assert bind['parameter_snapshots'] == 1
    assert bind['native_calls']['bind_typed'] == bind['native_calls']['prepare_dispatch_template'] == 1
    assert export['parameter_snapshots'] == export['native_groups'] == 0


@pytest.mark.gpu
@pytest.mark.parametrize('path', ['direct', 'prepared'])
def test_wire_probe_separates_first_and_warm_submissions(cuda_device, path):
    from bench.issue457.submission import measure
    from reloc_torch.fast import _load_native_views

    if path == 'prepared' and _load_native_views() is None:
        pytest.skip('optional Torch bridge unavailable')
    row = measure('small', path)
    first, warm = (row['work'][phase] for phase in ('first', 'warm'))
    assert first['native_groups'] == 1
    assert first['full_views'] == 4
    assert warm['native_calls']['submit_dispatch_group'] == 10
    assert warm['parameter_snapshots'] == 0
    assert len(row['completed_ns']) == len(row['submit_ns']) >= 30
    if path == 'direct':
        assert warm['python_requests'] == 20
        assert warm['reports'] == 10  # close reuses the immutable wait snapshot
        assert warm['python_groups'] == warm['native_groups'] == 10
        assert warm['full_views'] == 40
        assert warm['rebinds'] == 0
    else:
        assert warm['rebinds'] == 10
        assert warm['full_views'] == warm['native_groups'] == warm['python_requests'] == 0
        assert warm['reports'] == 0
