"""Frozen COCO cases and paired decisions for the #430 search."""
import pytest

from bench.issue401.detr import FX, PAIRS, SEPARATE, STACK
from bench.issue401.graph_study import REPEAT
from bench.issue430.search import DETECT, HOLDOUT, PAIR_LIST, STUDY, describe, qualify


def test_search_matrix_and_image_isolation():
    assert PAIR_LIST[:3] == tuple(PAIRS.values())
    assert PAIR_LIST[3] == (PAIRS[0][0][::-1], *PAIRS[0][:0:-1])
    assert len(PAIR_LIST) == 20 and HOLDOUT == 12
    used = {x for ids, *_ in PAIR_LIST[:HOLDOUT] for x in ids}
    held = [x for ids, *_ in PAIR_LIST[HOLDOUT:] for x in ids]
    assert len(set(held)) == 16 and used.isdisjoint(held)
    cases = STUDY.schedule("validation")
    assert len(cases) == 40 + 2*len(DETECT)
    for i, pair in enumerate(PAIR_LIST):
        for pinned in (False, True):
            name = f"pixels/{2*i+int(pinned)}"
            desc = describe(name)
            assert desc["pair"] == i and desc["pinned"] == pinned
            assert desc["held_out"] == (i >= HOLDOUT)
            assert cases[name] == pair
            assert (name.replace("pixels", "request") in cases) == (i in DETECT)
            assert set(STUDY.wires(name)) == {FX, REPEAT, STACK, SEPARATE, *STUDY.modes}
            assert STUDY.wires(name)[STACK] == desc["output_bytes"]
    assert describe("pixels/26")["padding_pct"] == 0
    assert describe("pixels/0")["padding_pct"] > 65


def test_paired_gates_require_both_controls_and_separate_detection():
    def times(v, tail=120):
        return dict(p50_us=[v]*7, p95_us=[tail]*7)

    a = times(100)
    assert qualify(a, a, times(97.5), detector=False)["thresholds"] == [2]
    assert qualify(a, a, times(96), detector=False)["thresholds"] == [2, 3]
    assert not qualify(a, times(97), times(96), detector=False)["thresholds"]
    noisy = dict(times(95), p50_us=[95, 95, 95, 95, 110, 110, 110])
    assert not qualify(a, a, noisy, detector=False)["thresholds"]
    assert qualify(a, a, times(100.5), detector=True)["noninferior"]
    assert not qualify(a, a, times(102), detector=True)["noninferior"]
    assert not qualify(a, a, times(99, 125), detector=True)["noninferior"]
    with pytest.raises(ValueError):
        qualify(a, a, dict(times(96), p50_us=[96]*6), detector=False)


def test_trace_separates_source_pinning_staging_and_completion():
    from bench.issue430.activity import SearchProfile, pixel_cases, search_activity

    assert len(pixel_cases(SearchProfile())) == 40
    row = dict(copies=[[1, 1, 12, 10, 50], [1, 1, 24, 60, 75]], wall_ns=100,
               kernels=[[13, 78, 83]], runtime=[["cudaDeviceSynchronize", 0, 1],
               ["cudaStreamSynchronize", 5, 52], ["cudaStreamSynchronize", 58, 76],
               ["cudaDeviceSynchronize", 90, 98]])
    stats = search_activity(row, "pixels/1", FX)
    assert stats["stream_syncs"] == 2 and stats["event_syncs"] == 0
    assert stats["before_h2d_ns"] == 10 and stats["kernel_ns"] == 5
    assert stats["pinned_bytes"] == 36
    with pytest.raises(ValueError, match="pinning"):
        search_activity(row, "pixels/0", FX)
    with pytest.raises(ValueError, match="pinning"):
        search_activity(row, "pixels/1", STACK)
    with pytest.raises(ValueError, match="synchronization"):
        search_activity(dict(row, runtime=row["runtime"][:-1]), "pixels/1", FX)


def test_budget_probe_checks_limits_and_only_accepts_explicit_staging_rejections():
    from bench.issue430.budgets import CASES, LIMITS, check
    from bench.issue430.geometry import BOTH

    assert LIMITS == (4, 8, 9, 18, 32, 64)
    assert set(CASES) == {f"pixels/{n}" for n in range(40)}
    ok = dict(status="ok", live=0, retained=0, scratch=0, fallbacks={}, executions=1,
              output_bytes=42645336, staging_bytes=0)
    check("pixels/0", BOTH, 4, ok)
    refused = dict(ok, status="resource_limit", executions=0, output_bytes=0)
    check("pixels/1", STACK, 4, refused)
    partial = dict(refused, live=16 << 20, staging_bytes=21322668)
    check("pixels/0", STACK, 18, partial)
    check("pixels/0", SEPARATE, 18, dict(partial, executions=1))
    with pytest.raises(ValueError):
        check("pixels/0", SEPARATE, 18, partial)
    staged = dict(ok, live=21 << 20, retained=21 << 20, staging_bytes=42645336)
    check("pixels/0", STACK, 32, staged)
    for arm, limit, record in [(BOTH, 4, refused), (BOTH, 8, dict(ok, scratch=1)),
                               (BOTH, 18, dict(ok, live=1)), (STACK, 18, staged),
                               (STACK, 8, dict(refused, status="unknown")),
                               (STACK, 32, refused), (STACK, 64, dict(staged, fallbacks={"x": 1})),
                               (SEPARATE, 32, staged)]:
        with pytest.raises(ValueError):
            check("pixels/0", arm, limit, record)


def test_only_native_resource_refusals_count_as_budget_exclusions():
    import pyreloc
    from bench.issue430.budgets import refused

    error = RuntimeError("execution")
    error.__cause__ = RuntimeError("transport")
    error.__cause__.__cause__ = pyreloc.TransferError("resource_limit: staging")
    assert refused(error)
    assert refused(error.__cause__.__cause__)
    assert not refused(RuntimeError("resource_limit: staging"))
    assert not refused(pyreloc.TransferError("resource_timeout: staging"))


def test_keep_fx_requires_inductor_execution_and_no_sym_transfer():
    from bench.issue430.keep_fx import KEEP, PROBE

    name = "pixels/1"
    assert len(PROBE.schedule("validation")) == 2*len(DETECT)
    assert PROBE.wires(name) == {FX: 13484628, REPEAT: 13484628, KEEP: 13484628}
    stats = dict(inductor_compiles=1, inductor_executions=24, native_executions=0,
                 plan_compiles=0, fallbacks={}, replaced_regions=0, live_handles=0)
    PROBE.verify_rewrite(name, KEEP, "torch.stack", stats)
    for field, value in [("inductor_executions", 23), ("inductor_compiles", 0),
                         ("replaced_regions", 1), ("live_handles", 1),
                         ("plan_compiles", 1), ("fallbacks", {"x": 1})]:
        with pytest.raises(ValueError):
            PROBE.verify_rewrite(name, KEEP, "torch.stack", dict(stats, **{field: value}))


def test_keep_fx_trace_compares_actual_kernels_and_synchronization():
    from bench.issue430.activity import verify_delegation
    from bench.issue430.keep_fx import KEEP

    row = dict(h2d_bytes=42, copies=2, pinned_bytes=42, stream_syncs=2, event_syncs=0,
               kernel_names=["triton_fused"], active_ns=25)
    arms = {k: [dict(row, active_ns=i+10)] for i, k in enumerate((FX, REPEAT, KEEP))}
    verify_delegation(arms)
    for change in (dict(kernel_names=[]), dict(kernel_names=["extra"]), dict(copies=3),
                   dict(pinned_bytes=0), dict(event_syncs=1)):
        with pytest.raises(ValueError, match="delegation"):
            verify_delegation({**arms, KEEP: [dict(row, **change)]})


def test_search_replay_rejects_mixed_or_missing_inputs():
    from bench.issue430.replay import verify_identity

    hashes = {str(k): f"{k:064x}" for ids, *_ in PAIR_LIST for k in ids}
    original = [hashes[str(i)] for ids, *_ in PAIRS.values() for i in ids]
    inputs = dict(pixels=original, image_sha256=hashes)
    identity = dict(target={"gpu": "local"}, inputs=inputs, revision="a"*40)
    other = dict(identity, revision="b"*40)
    verify_identity(identity, other)
    with pytest.raises(ValueError):
        verify_identity(identity, dict(other, target={"gpu": "remote"}))
    for bad in (dict(other, inputs=dict(inputs, pixels=original[::-1])),
                dict(other, inputs=dict(inputs, image_sha256={}))):
        with pytest.raises(ValueError):
            verify_identity(bad, bad)


def test_table_does_not_attribute_an_assembly_trace_to_the_detector():
    from bench.issue430.replay import table

    values = dict(first_us=[60], p50_us=[10], p95_us=[12], thresholds=[2])
    case = dict(input=describe("pixels/0"), arms={FX: values})
    data = dict(cases={"pixels/0": case, "request/0": case})
    trace = {"pixels/0": {FX: [dict(h2d_bytes=120, active_ns=22)]}}
    assembly, detection = table(data, trace)
    assert assembly["h2d_bytes"] == 120 and assembly["passes_2"] and not assembly["passes_3"]
    assert detection["h2d_bytes"] == detection["active_ns"] == ""
