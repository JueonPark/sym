"""The placement replay must include declines and the separate intact graph."""
import pytest


def test_placement_regret_counts_declines_and_intact_fx():
    from bench.issue401.placement import compare, SAMPLES
    block = dict(auto=110, intact=50, torch_cpu=100, torch_gpu=80, sym_cpu=140, sym_gpu=90)
    samples = [[block.copy() for _ in range(SAMPLES)] for _ in range(7)]
    result = compare(samples, 'torch_cpu', 'torch_cpu')
    assert result['best'] == 'intact'
    assert result['loss_us'] == 60
    assert result['regret_pct'] == pytest.approx(120)
    assert result['path_regret_pct'] == 100
    assert result['placement_regret_pct'] == 37.5
    del samples[0][0]['sym_gpu']
    with pytest.raises(ValueError):
        compare(samples, 'torch_cpu', 'torch_cpu')


def test_placement_rejects_changed_execution_and_mislabeled_traffic():
    from bench.issue401.placement import check_dispatch
    observed = dict(dispatches={'cpu_reference': 1, 'cuda_relocate_f32': 2}, payload=2560)
    check_dispatch(observed, 'h2d', True, 1, 'sym_gpu', 1)
    for change in (dict(dispatches={'cpu_reference': 3}), dict(payload=2048)):
        with pytest.raises(ValueError):
            check_dispatch(dict(observed, **change), 'h2d', True, 1, 'sym_gpu', 1)
