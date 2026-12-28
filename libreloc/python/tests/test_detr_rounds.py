"""The same DETR output shape can hide different transfers and consumers."""
import pytest


def test_separate_and_stack_are_distinct_despite_equal_wire_bytes():
    from bench.issue401.detr import STUDY, FX, STACK, SEPARATE
    name = "pixels/0"
    assert STUDY.wires(name) == {FX: 13484628, STACK: 42645336, SEPARATE: 42645336}
    assert STUDY.wires("pixels/1")[FX] != STUDY.wires(name)[FX]
    costs = STUDY.evidence_for(name, {}, "fit", {FX: [200], STACK: [50], SEPARATE: [100]})
    assert STUDY.choose(name, {}, costs)["selected_id"] == STACK
    for other in ("request/0", "pixels/1", "pixels/2"):
        assert STUDY.choose(other, {}, costs)["reason"] == "baseline_cost_unknown"


def test_padded_stack_requires_every_member_and_no_fallback():
    from bench.issue401.detr import STUDY, STACK, SEPARATE
    from bench.issue401.graph_study import WARMUPS
    calls = 1 + WARMUPS + STUDY.samples
    after = "torch.ops.reloc_torch.stack_transfer.default([a, b])"
    stats = dict(replaced_regions=1, plan_compiles=1, native_executions=calls,
                 folded_executions=calls, fallbacks={}, staging_decisions={"pageable:unconfigured_threshold": 2*calls},
                 staging_bytes=42645336*calls)
    STUDY.verify_rewrite("request/0", STACK, after, stats)
    for change in (dict(staging_bytes=13484628*calls), dict(replaced_regions=2),
                   dict(fallbacks={"guard": 1}), dict(staging_decisions={})):
        with pytest.raises(ValueError):
            STUDY.verify_rewrite("request/0", STACK, after, dict(stats, **change))
    with pytest.raises(ValueError):
        STUDY.verify_rewrite("request/0", SEPARATE, after, stats)


def test_graph_regret_includes_both_rewrites_and_the_declared_horizon():
    from bench.issue401.detr import STUDY, FX, SEPARATE, STACK
    from bench.issue401.graph_study import ROUNDS, compare
    block = {FX: 120, SEPARATE: 110, STACK: 100, "auto": 120, "eager": 90}
    cases = [dict(samples=[block.copy() for _ in range(STUDY.samples)], selection_us=40)
             for _ in range(ROUNDS)]
    result = compare(cases, FX, STUDY.wires("pixels/0"), STUDY.samples)
    assert result["best"] == STACK
    assert result["regret_pct"] == pytest.approx(20)
    assert result["amortized_regret_pct"] == pytest.approx(22)
    del cases[0]["samples"][0][SEPARATE]
    with pytest.raises(ValueError):
        compare(cases, FX, STUDY.wires("pixels/0"), STUDY.samples)
