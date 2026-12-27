"""CPU-only regression for the constrained D2H decisions from #400."""
import json
from pathlib import Path
import sqlite3

import pytest


def historical_cases():
    path = Path(__file__).resolve().parents[3] / "docs/qualification/d2h-bytes/results.json"
    return json.loads(path.read_text())["sizes"]


def test_replay_compares_only_eligible_forced_rows_and_preserves_inductor():
    from bench.issue401.replay import replay

    # Changing the order must not change the budget for a given shape.
    cases = historical_cases()
    cases.reverse()
    rows = sorted(replay(cases), key=lambda row: row["cap_mib"])
    assert [row["cap_mib"] for row in rows] == [12, 48, 96]
    assert [round(row["path_regret_pct"], 1) for row in rows] == [8.8, 122.5, 93.5]
    for row in rows:
        assert row["eligible_cuts"] == [0, 1, 2, 3, 4]
        assert row["selected_cut"] == 4 and row["best_cut"] == 0
        assert row["original_ms"] < row["best_forced_ms"] < row["selected_forced_ms"]
    assert rows[-1]["original_ms"] == pytest.approx(7.074, abs=0.001)
    assert rows[-1]["estimated_ms"] == pytest.approx(12.111, abs=0.001)


def test_replay_rejects_mislabeled_forced_measurement():
    from bench.issue401.replay import replay

    cases = historical_cases()
    cases[0]["arms"]["cut0"]["selected"]["cut"] = 4
    with pytest.raises(ValueError, match="cut0"):
        replay(cases)


def test_trace_requires_one_matching_download_in_each_range():
    from bench.issue401.trace import check_copies

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE NVTX_EVENTS(text, start, end);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind, bytes, streamId, start, end);
        INSERT INTO NVTX_EVENTS VALUES ('limited_host', 10, 90);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2, 128, 3, 20, 25);
    """)
    arms = {"limited_host": {"expected_bytes": 128}}
    assert check_copies(db, arms)["limited_host"]["bytes"] == 128
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET copyKind=1")
    with pytest.raises(ValueError, match="limited_host"):
        check_copies(db, arms)
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET copyKind=2, bytes=64")
    with pytest.raises(ValueError, match="limited_host"):
        check_copies(db, arms)
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2, 64, 3, 30, 35)")
    with pytest.raises(ValueError, match="limited_host"):
        check_copies(db, arms)
    db.close()
