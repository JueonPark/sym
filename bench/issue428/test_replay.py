"""CPU checks for the indexed GraphSAGE replay."""
import json

import pytest

from .replay import comparison, intervals, read, repeatable


def test_timing_and_gate():
    control = dict(ns=[100] * 7, labels=0, logits=0, nonexact=0)
    fast = dict(ns=[90] * 6 + [200], labels=0, logits=0, nonexact=0)
    first = comparison(fast, control)
    assert first["p50_ns"] == 90 and first["p95_ns"] == 200
    assert first["paired_wins"] == 6
    assert repeatable([first] * 3)
    assert not repeatable([first] * 2)
    assert not repeatable([first, first, comparison(control, control)])
    for key in ("labels", "logits"):
        for left, right in ((fast | {key: 1}, control), (fast, control | {key: 1})):
            row = comparison(left, right)
            assert not row["win"] and not repeatable([row] * 3)
    with pytest.raises(ValueError):
        comparison(fast, control | dict(ns=[90]))


def test_profile_gaps_exclude_overlap_and_edge():
    # Two streams overlap, then a gap before the last feature copy.
    copies = [[1, 1, 60, 10, 20], [1, 1, 60, 18, 30], [1, 1, 20, 32, 37],
              [1, 0, 32, 50, 52]]
    assert intervals(copies, 140, 32) == dict(
        first_ns=10, active_ns=25, gaps_ns=2, edge_ns=2, chunks=3, d2h=0)
    with pytest.raises(ValueError):
        intervals(copies, 141, 32)


def test_replay_rejects_missing_or_duplicate_batches(tmp_path):
    path = tmp_path / "test.jsonl"
    args = dict(budgets=[4], tasks=["lookup"], prepared=[1], pins=["pinned"], batches=["0"],
                split="explore", threads=1, rounds=1, arms=["auto"])
    case = dict(task="lookup", pin="pinned", prepared=True, mib=4, batch="0", threads=1,
                arms=dict(inductor=dict(ns=[100]), auto=dict(ns=[90], final=dict(workers=0))),
                skipped={}, order=[["auto", "inductor"]])
    for count in (0, 1, 2):
        path.write_text(json.dumps(dict(args=args)) + "\n" + (json.dumps(case) + "\n") * count)
        if count == 1:
            assert list(read(path)) == [case]
        else:
            with pytest.raises(ValueError):
                list(read(path))
