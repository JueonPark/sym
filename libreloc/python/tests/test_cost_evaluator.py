"""Exact completed costs and graph decisions, without a compiler or accelerator."""
from pathlib import Path
import struct

import pytest

import pyreloc


def plan(shape=(34,), scale=127, original=0):
    return pyreloc.load_d2h_plan(struct.pack(
        f"<4s11I{len(shape)}q", b"RPLN", 5, 0, scale, original, len(shape), *range(6), *shape))


def context(program, **changes):
    values = dict(graph="graph", endpoint="completed_graph", target="A", state="cold",
                  fusion_known=True)
    return pyreloc.CostContext(program, **(values | changes))


def cost(ctx, row, upper, **kwargs):
    return pyreloc.CompletedCost(ctx, row, "sample-" + row, lower_us=upper - 20,
                                 median_us=upper - 10, upper_us=upper, **kwargs)


FX = "intact_fx"
CPU = "torch_stages.v1@0/pageable"
WIDEN = "torch_stages.v1@1/pageable"
CLAMP = "torch_stages.v1@2/pageable"
FUSED = "triton_pack.v1@5/pageable"
PINNED = "triton_pack.v1@5/pinned"
BASE = "sample-" + FX


def cases():
    fixture = Path(__file__).resolve().parents[2] / "test" / "cost-decisions.txt"
    for line in fixture.read_text().splitlines():
        if line and not line.startswith("#"):
            name, *values = line.split()
            yield pytest.param(values, id=name)


@pytest.mark.parametrize("values", list(cases()))
def test_shared_decisions(values):
    (target, known, triton, cap, floor, fraction, baseline, cut0, cut1, cut2,
     fused, pair, expected, reason) = values
    program = plan()
    measured = context(program)
    query = context(program, target=target, fusion_known=bool(int(known)))
    evidence = []
    if float(baseline):
        evidence.append(cost(measured, FX, float(baseline) + 20))
    for row, upper in [(CPU, cut0), (CLAMP, cut2), (WIDEN, cut1), (FUSED, fused)]:
        if float(upper):
            paired = (BASE, float(pair)) if pair != "-" and row == CPU else None
            evidence.append(cost(measured, row, float(upper), paired=paired))
    result = pyreloc.select(program, query, evidence, triton=bool(int(triton)),
                            max_device_bytes=int(cap), min_saving_us=float(floor),
                            relative_margin=float(fraction))
    assert result["action"] == ("keep_fx" if expected == "-" else "choose")
    assert result["selected_id"] == (None if expected == "-" else expected)
    assert result["reason"] == reason
    assert len(result["rows"]) == 14
    if pair != "-":
        assert result["comparison"]["paired"]
        assert result["comparison"]["saving_lower_us"] == float(pair)


def test_matching_includes_recipe_graph_endpoint_target_and_resource_state():
    program = plan()
    ctx = context(program)
    evidence = [cost(ctx, FX, 120, components_us={"gpu": 50, "d2h": 35})]
    price = pyreloc.estimate(ctx, FX, evidence)
    assert price["status"] == "known" and price["evidence_id"] == BASE
    assert (price["lower_us"], price["median_us"], price["upper_us"]) == (100, 110, 120)
    assert price["components_us"] == {"gpu": 50, "d2h": 35}
    for query in (context(program, graph="other"), context(program, endpoint="full_request"),
                  context(program, target="B"), context(program, state="warm"),
                  context(plan((2, 17))), context(plan(scale=255)), context(plan(original=5))):
        assert pyreloc.estimate(query, FX, evidence) == dict(status="unknown", reason="no_matching_evidence")
    assert pyreloc.estimate(ctx, CPU, evidence)["status"] == "unknown"
    assert pyreloc.estimate(ctx, FX, evidence * 2)["reason"] == "ambiguous_evidence"
    assert pyreloc.select(plan(original=5), ctx, evidence, triton=True)["reason"] == "plan_mismatch"


def test_eager_fallback_is_never_the_intact_graph_and_limits_precede_pricing():
    program = plan()
    ctx = context(program)
    evidence = [cost(ctx, "eager_fallback", 150), cost(ctx, FUSED, 30)]
    result = pyreloc.select(program, ctx, evidence, triton=True)
    assert result["reason"] == "baseline_cost_unknown"
    assert result["baseline"]["status"] == "unknown"
    evidence.append(cost(ctx, FX, 150))
    result = pyreloc.select(program, ctx, evidence, triton=True, force_cut=5, max_device_bytes=33)
    assert result["action"] == "keep_fx" and result["reason"] == "no_eligible_candidate"
    assert all(row["exclusion"] and row["estimate"] is None for row in result["rows"])
    assert result["rows"][-2]["exclusion"] == "device_scratch"


def test_unprofiled_4k_example_preserves_fx_and_reports_each_eligible_cut():
    program = plan((3, 2160, 3840), scale=255)
    result = pyreloc.select(program, context(program), [], triton=False, max_device_bytes=96 << 20)
    assert result["action"] == "keep_fx" and result["reason"] == "baseline_cost_unknown"
    eligible = [r for r in result["rows"] if r["exclusion"] is None]
    assert [r["id"] for r in eligible] == [f"torch_stages.v1@{i}/pageable" for i in range(5)]
    assert all(r["estimate"]["reason"] == "no_matching_evidence" for r in eligible)


def test_paired_saving_is_specific_to_the_measured_incumbent():
    program = plan()
    ctx = context(program)
    evidence = [cost(ctx, FX, 220), cost(ctx, CPU, 205, paired=("stale", 50))]
    result = pyreloc.select(program, ctx, evidence, triton=True)
    assert result["reason"] == "insufficient_gain"
    assert result["comparison"] == dict(id=CPU, paired=False, saving_lower_us=-5, required_us=10)
    assert result["rows"][0]["estimate"] == pyreloc.estimate(ctx, CPU, evidence)


def test_upper_bound_ranks_before_median_and_evidence_order():
    program = plan()
    ctx = context(program)
    evidence = [cost(ctx, FX, 220), cost(ctx, CPU, 120),
                pyreloc.CompletedCost(ctx, WIDEN, "wide", lower_us=50, median_us=60, upper_us=130)]
    for ordering in (evidence, evidence[::-1]):
        result = pyreloc.select(program, ctx, ordering, triton=False)
        assert result["selected_id"] == CPU
        assert result["comparison"]["saving_lower_us"] == 80


def test_unknown_resource_state_cannot_match_itself():
    program = plan()
    ctx = context(program, state="unknown")
    result = pyreloc.select(program, ctx, [cost(ctx, FX, 220), cost(ctx, CPU, 120)], triton=False)
    assert result["action"] == "keep_fx"
    assert result["baseline"]["reason"] == "incomplete_context"


def test_auto_pinning_needs_a_gain_over_the_matching_pageable_row():
    program = plan()
    ctx = context(program)
    options = dict(triton=True, max_pinned_bytes=136)
    evidence = [cost(ctx, FX, 220), cost(ctx, PINNED, 100)]
    missing = pyreloc.select(program, ctx, evidence, **options)
    assert missing["rows"][-1]["exclusion"] == "pageable_cost_unknown"
    assert missing["action"] == "keep_fx"
    forced = pyreloc.select(program, ctx, evidence, **options, pinning="pinned")
    assert forced["selected_id"] == PINNED
    equal = pyreloc.select(program, ctx, evidence + [cost(ctx, FUSED, 130)], **options)
    assert equal["rows"][-1]["exclusion"] == "insufficient_pinning_gain"
    assert equal["selected_id"] == FUSED
    win = pyreloc.select(program, ctx, evidence + [cost(ctx, FUSED, 131)], **options)
    assert win["selected_id"] == PINNED


def test_lower_pinned_peak_breaks_a_latency_and_device_tie_before_id():
    program = plan()
    ctx = context(program)
    evidence = [cost(ctx, FX, 220), cost(ctx, WIDEN, 140), cost(ctx, CLAMP, 100),
                cost(ctx, "torch_stages.v1@1/pinned", 100)]
    result = pyreloc.select(program, ctx, evidence, triton=False, max_pinned_bytes=136)
    assert result["selected_id"] == CLAMP


@pytest.mark.parametrize("bad", [dict(lower_us=-1), dict(upper_us=float("nan")),
                                 dict(lower_us=0, median_us=0, upper_us=0),
                                 dict(median_us=float("inf")), dict(median_us=88),
                                 dict(components_us={"cpu": -1}), dict(paired=(BASE, float("nan")))])
def test_bad_evidence_cannot_authorize_a_rewrite(bad):
    program = plan()
    ctx = context(program)
    fields = dict(lower_us=60, median_us=70, upper_us=80)
    candidate = pyreloc.CompletedCost(ctx, CPU, "sample", **(fields | bad))
    result = pyreloc.select(program, ctx, [cost(ctx, FX, 220), candidate], triton=True)
    assert result["action"] == "keep_fx"
    assert result["rows"][0]["estimate"] == dict(status="unknown", reason="invalid_evidence")


@pytest.mark.parametrize("bad", [dict(min_saving_us=-1), dict(relative_margin=float("nan"))])
def test_invalid_policy_is_rejected(bad):
    program = plan()
    with pytest.raises(ValueError):
        pyreloc.select(program, context(program), [], triton=True, **bad)
