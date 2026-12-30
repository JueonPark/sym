"""Nsight checks for DETR. No CUDA or model assets required."""
import sqlite3

import pytest

from bench.issue428.extract import extract
from bench.issue430.activity import activity, report


def test_range_correlation_and_concurrent_h2d_intervals():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text);
            INSERT INTO NVTX_EVENTS VALUES (0, 100, '430:pixels/0:fx:0'), (110, 140, '435:lookup');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1, 3, 1), (5, 7, 2),
                (30, 32, 3), (34, 35, 4), (113, 115, 5);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, correlationId, copyKind, srcKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10, 25, 1, 1, 0, 10),
                (20, 30, 2, 1, 0, 10), (40, 45, 3, 1, 0, 20), (116, 125, 5, 1, 1, 60);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, correlationId, shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (60, 85, 4, 99);
        """)
        assert list(extract(db)) == ["435:lookup"]
        records = extract(db, prefix="430")
    assert list(records) == ["430:pixels/0:fx:0"]
    result = activity(records["430:pixels/0:fx:0"], 40)
    assert result == dict(h2d_bytes=40, copies=3, active_ns=25, span_ns=35, kernels=1)


def test_extra_or_missing_payload_cannot_be_reported_as_compact():
    row = dict(copies=[[1, 0, 10, 100, 200]], kernels=[])
    with pytest.raises(ValueError, match="payload"):
        activity(row, 20)
    row["copies"].append([2, 0, 10, 250, 300])
    with pytest.raises(ValueError, match="unexpected transfer"):
        activity(row, 10)


def test_incomplete_profile_rejected():
    with pytest.raises(ValueError, match="missing CUDA range"):
        report({})


@pytest.mark.parametrize("intervals", [
    [(10, 15), (8, 18)], [(20, 10), (30, 40)], [(5, 10), (20, 101)],
])
def test_invalid_copy_timestamps_rejected(intervals):
    row = dict(wall_ns=100, copies=[[1, 0, 5, *t] for t in intervals], kernels=[])
    with pytest.raises(ValueError, match="interval"):
        activity(row, 10)
