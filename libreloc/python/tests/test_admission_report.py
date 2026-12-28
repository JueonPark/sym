"""Replay requires retained FX or exactly one validated implementation."""
import pytest


def test_reject_folded_or_fallback_when_fx_was_kept():
    from bench.issue401.admission_report import check_action

    decision = dict(action="keep_fx", selected_id=None,
                    observed=dict(row_id=None, executions=0, bytes=0, fallbacks={}, dispatches={}))
    arm = dict(handles=0, intact=True, folded=0, fallbacks={}, decision=decision, inductor=11)
    check_action(arm, 11)
    for change in (dict(handles=1), dict(intact=False), dict(folded=1), dict(fallbacks={"bad": 1})):
        with pytest.raises(ValueError):
            check_action(dict(arm, **change), 11)


def test_paired_request_tail_uses_process_level_differences():
    from bench.issue401.admission_report import request_summary

    rounds = [{"intact_fx": [100+i]*40, "admit": [101+i]*40,
               "transparent": [99+i]*40, "compat": [113+i]*40} for i in range(7)]
    rounds[0]["admit"][-3:] = [120]*3
    summary = request_summary(rounds)
    assert summary["admit"]["delta_us"]["median"] == 1
    assert summary["admit"]["delta_us"]["max"] == 20
    assert summary["admit"]["p95_us"]["median"] == 105
    assert not summary["admit"]["within_margin"]


def test_selected_path_requires_observed_wire_and_matching_provider():
    from bench.issue401.admission_report import check_action

    name = "triton_pack.v1@5/pageable"
    observed = dict(row_id=name, executions=2, bytes=256, fallbacks={}, dispatches={"triton_pack": 2})
    arm = dict(handles=1, intact=False, folded=2, fallbacks={}, expected_bytes=128, inductor=2,
               decision=dict(action="choose", selected_id=name, observed=observed))
    check_action(arm, 2)
    with pytest.raises(ValueError):
        check_action(dict(arm, expected_bytes=256), 2)
    observed["dispatches"] = {"torch_stages": 2}
    with pytest.raises(ValueError):
        check_action(arm, 2)


def test_tail_bounds_use_order_statistics():
    from bench.issue401.admission_report import quantile_bounds

    assert quantile_bounds(range(1, 281)) == (258, 274)
