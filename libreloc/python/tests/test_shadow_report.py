"""Fail closed on mixed-up or incomplete observations."""
import pytest


def pair():
    observed = dict(row_id="path", executions=11, dispatches={"torch_stages": 11},
                    bytes=44, fallbacks={})
    compat = dict(rewrite="g", dispatches=observed["dispatches"], fallbacks={},
                  observed_bytes_per_call=4, executions=11, cut=4,
                  pinned_bytes=0, implementation="torch_stages")
    decision = dict(decision_id="a", heuristic=dict(id="path", cut=4, pinned_bytes=0,
                                                     implementation="torch_stages", expected_bytes=4),
                    observed=observed)
    return compat, dict(compat, decision=decision)


def test_check_pair_detects_wrong_execution_or_rewrite():
    from bench.issue401.shadow_report import check_pair

    a, b = pair()
    check_pair(a, b)
    with pytest.raises(ValueError):
        check_pair(dict(a, rewrite="mutated"), b)
    b["decision"]["observed"]["row_id"] = "proposal"
    with pytest.raises(ValueError):
        check_pair(a, b)


def test_trace_pair_requires_matching_kernel_sequence():
    from bench.issue401.shadow_report import check_kernels

    sample = dict(copy=dict(bytes=4, copyKind=2), kernels=["cast", "mul"])
    check_kernels(sample, sample, 4)
    with pytest.raises(ValueError):
        check_kernels(sample, dict(sample, kernels=["cast"]), 4)
    with pytest.raises(ValueError):
        check_kernels(sample, sample, 2)
