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


def test_eager_zero_pad_clones_are_separate_from_uploads():
    shapes = ((3, 4), (5, 7))
    row = dict(wall_ns=100, copies=[[1, 0, 144, 10, 20], [1, 0, 420, 25, 35],
                                    [8, 2, 420, 40, 45]], kernels=[])
    result = activity(row, 564, eager_shapes=shapes)
    assert result == dict(h2d_bytes=564, copies=2, active_ns=20, span_ns=25, kernels=0,
                          d2d_bytes=420, d2d_copies=1, d2d_ns=5)
    with pytest.raises(ValueError, match="unexpected transfer"):
        activity(row, 564)
    for extra in ([], [[8, 2, 144, 40, 45]], [[8, 2, 420, 40, 101]]):
        with pytest.raises(ValueError, match="D2D"):
            activity(dict(row, copies=row["copies"][:2]+extra), 564, eager_shapes=shapes)


@pytest.mark.parametrize("intervals", [
    [(10, 15), (8, 18)], [(20, 10), (30, 40)], [(5, 10), (20, 101)],
])
def test_invalid_copy_timestamps_rejected(intervals):
    row = dict(wall_ns=100, copies=[[1, 0, 5, *t] for t in intervals], kernels=[])
    with pytest.raises(ValueError, match="interval"):
        activity(row, 10)


def test_extended_trace_correlates_fill_and_caller_stream():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text);
            INSERT INTO NVTX_EVENTS VALUES (100, 200, '430:direct');
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES (1, 'cudaMemsetAsync_v3020'), (2, 'cudaMemcpy2DAsync_v3020');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (101, 103, 9, 1), (103, 105, 10, 2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start, end, correlationId, value, bytes, streamId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (105, 115, 9, 0, 20, 4), (50, 80, 8, 0, 80, 3);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, correlationId, copyKind, srcKind, bytes, streamId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (116, 125, 10, 1, 1, 10, 4);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, correlationId, shortName);
        """)
        row = extract(db, prefix="430", details=True)["430:direct"]
    assert row["fills"] == [[0, 20, 4, 5, 15]]
    assert row["copy_streams"] == [4]
    assert row["runtime"] == [["cudaMemsetAsync", 1, 3], ["cudaMemcpy2DAsync", 3, 5]]


def test_direct_trace_rejects_missing_work_or_extra_sync():
    from bench.issue430.activity import direct_activity

    row = dict(wall_ns=110, fills=[[0, 240, 4, 1, 9]], copy_streams=[4]*6,
               copies=[[1, 0, 12, 10*i, 10*i+5] for i in range(1, 7)], kernels=[],
               runtime=[["cudaDeviceSynchronize", 0, 1], ["cudaMemsetAsync", 1, 2]]
               + [["cudaMemcpy2DAsync", 3*i, 3*i+1] for i in range(1, 7)]
               + [["cudaStreamSynchronize", 20, 89], ["cudaDeviceSynchronize", 90, 95]])
    shapes = ((1, 3), (3, 1))
    assert direct_activity(row, 240, shapes)["fill_ns"] == 8
    with pytest.raises(ValueError, match="plane"):
        direct_activity(row, 240, ((1, 4), (2, 1)))
    for field, value in [("fills", []), ("fills", [[1, 240, 4, 1, 9]]),
                         ("fills", [[0, 240, 4, 1, 11]]), ("copy_streams", [4]*5 + [3]),
                         ("kernels", [[2, 70, 80]]), ("runtime", row["runtime"][:-1]),
                         ("runtime", row["runtime"] + [["cudaDeviceSynchronize", 95, 100]]),
                         ("runtime", row["runtime"] + [["cudaStreamSynchronize", 90, 91]])]:
        with pytest.raises(ValueError):
            direct_activity(dict(row, **{field: value}), 240, shapes)


def test_geometry_trace_requires_both_rectangles_and_compact_copies():
    from bench.issue430.activity import direct_activity
    from bench.issue430.geometry import BOTH

    # RGB images in a 5x7 batch. The two pads occupy 3 columns and 2 rows.
    names = (["cudaDeviceSynchronize"] + ["cudaMemset2DAsync"]*2
             + ["cudaMemcpy2DAsync"]*2 + ["cudaStreamSynchronize", "cudaDeviceSynchronize"])
    row = dict(wall_ns=100, copies=[[1, 0, 240, 20, 40], [1, 0, 252, 42, 60]],
               copy_streams=[4, 4], kernels=[], fills=[[0, 180, 4, 5, 9], [0, 168, 4, 11, 15]],
               runtime=[[name, i, i+1] for i, name in enumerate(names)])

    def check(record):
        return direct_activity(record, 840, ((5, 4), (3, 7)), path=BOTH)

    result = check(row)
    assert result["zero_bytes"] == 348 and result["fill_ns"] == 8
    assert result["pitched_calls"] == 2
    assert result["copy_apis"] == ["cudaMemcpy2DAsync"]*2
    assert result["fill_apis"] == ["cudaMemset2DAsync"]*2
    for key, value in [("fills", []), ("fills", [[0, 348, 4, 5, 15]]),
                       ("fills", [[0, 180, 4, 5, 12], [0, 168, 4, 11, 15]]),
                       ("copies", [[1, 0, 492, 20, 60]]), ("copy_streams", [4, 7]),
                       ("runtime", row["runtime"] + [["cudaFree", 95, 97]])]:
        with pytest.raises(ValueError):
            check(dict(row, **{key: value}))


def test_extra_geometry_profiles_are_not_timing_cases():
    from bench.issue430.activity import GeometryProfile, pixel_cases
    from bench.issue430.geometry import BOTH, STUDY

    profile = GeometryProfile()
    assert pixel_cases(STUDY) == ["pixels/0", "pixels/1", "pixels/2"]
    assert pixel_cases(profile) == pixel_cases(STUDY) + ["pixels/3", "pixels/4"]
    equal = profile.plan("pixels/3", BOTH)
    assert equal["copy_modes"] == ["contiguous"]*2
    assert not equal["fill_modes"] and not equal["zero_bytes"]
    corner = profile.plan("pixels/4", BOTH)
    assert corner["copy_modes"] == ["3d", "contiguous"]
    assert corner["fill_modes"] == ["3d", "2d"]


def test_corner_fill_can_have_one_gpu_event_per_channel():
    from bench.issue430.activity import direct_activity
    from bench.issue430.geometry import BOTH

    names = ["cudaDeviceSynchronize", "cudaMemset3DAsync", "cudaMemset2DAsync",
             "cudaMemcpy3DAsync", "cudaMemcpyAsync", "cudaStreamSynchronize",
             "cudaDeviceSynchronize"]
    row = dict(copies=[[1, 0, 144, 20, 40], [1, 0, 420, 42, 60]],
               copy_streams=[4, 4], kernels=[], runtime=[[n, i, i+1] for i, n in enumerate(names)])

    def check(sizes):
        fills = [[0, size, 4, 2*i, 2*i+1] for i, size in enumerate(sizes)]
        return direct_activity(dict(row, fills=fills), 840, ((3, 4), (5, 7)), path=BOTH)

    for sizes in ([108, 168], [36, 36, 36, 168]):
        result = check(sizes)
        assert result["fill_events"] == len(sizes)
        assert result["zero_bytes"] == 276
    with pytest.raises(ValueError, match="fill sizes"):
        check([36, 36, 35, 169])


def test_equal_pair_reuses_one_plan_but_executes_both_regions():
    from bench.issue401.detr import SEPARATE
    from bench.issue430.activity import GeometryProfile

    profile = GeometryProfile()
    graph = "torch.stack([reloc_torch.transfer.default(a), reloc_torch.transfer.default(b)])"
    stats = dict(replaced_regions=2, plan_compiles=1, native_executions=14,
                 folded_executions=14, fallbacks={})
    profile.verify_graph("pixels/3", SEPARATE, graph, stats)
    with pytest.raises(ValueError):
        profile.verify_graph("pixels/3", SEPARATE, graph, dict(stats, native_executions=7))
    with pytest.raises(ValueError):
        profile.verify_graph("pixels/4", SEPARATE, graph, stats)


def test_no_fill_for_equal_geometry():
    from bench.issue430.activity import direct_activity
    from bench.issue430.geometry import BOTH

    names = ["cudaDeviceSynchronize", "cudaMemcpyAsync", "cudaMemcpyAsync",
             "cudaStreamSynchronize", "cudaDeviceSynchronize"]
    record = dict(copies=[[1, 0, 24, 15, 30], [1, 0, 24, 31, 50]], copy_streams=[2, 2],
                  kernels=[], fills=[], runtime=[[n, i, i+1] for i, n in enumerate(names)])
    shapes = ((2, 1), (2, 1))
    row = direct_activity(record, 48, shapes, path=BOTH)
    assert not row["fill_apis"] and row["zero_bytes"] == row["fill_ns"] == 0
    assert row["copy_apis"] == ["cudaMemcpyAsync"]*2
    record["runtime"].insert(1, ["cudaMemsetAsync", 1, 2])
    with pytest.raises(ValueError, match="submission"):
        direct_activity(record, 48, shapes, path=BOTH)
