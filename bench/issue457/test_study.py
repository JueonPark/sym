"""Offline aggregation keeps independent processes as the unit of replication."""
from copy import deepcopy

import pytest


def observations():
    from bench.issue457.study import CASES, SAMPLES
    result = []
    for i in range(4):
        row = dict(setup_ns=1000, bind_ns=1100, first_ns=1200,
                   completed_ns=[1000] * 47 + [2000] * 3, submit_ns=[500] * SAMPLES,
                   memory={'prepared_bytes': 100}, work={'warm': {'reports': 0}})
        if i == 0:
            row['completed_ns'] = [50000] * SAMPLES
        result.append(dict(pid=100 + i, metadata={'revision': 'sample'},
                           cases={case: deepcopy(row) for case in CASES[i:] + CASES[:i]}))
    return result


def test_replay_uses_per_process_percentiles():
    from bench.issue457.study import summarize
    row = summarize(observations())['small/direct']
    assert row['completed_us'] == {'p50': 1, 'p95': 2}
    assert row['submit_us'] == {'p50': .5, 'p95': .5}


@pytest.mark.parametrize('change', ['pid', 'revision', 'missing', 'nan', 'work'])
def test_incomparable_or_incomplete_runs_are_rejected(change):
    from bench.issue457.study import summarize
    runs = observations()
    row = runs[0]['cases']['small/direct']
    if change == 'pid':
        runs[0]['pid'] = runs[1]['pid']
    elif change == 'revision':
        runs[0]['metadata']['revision'] = 'other'
    elif change == 'missing':
        row['submit_ns'].pop()
    elif change == 'nan':
        row['completed_ns'][0] = float('nan')
    else:
        row['work']['warm']['reports'] += 1
    with pytest.raises(ValueError):
        summarize(runs)
