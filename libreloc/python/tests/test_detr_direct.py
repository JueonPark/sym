"""CPU validation for the direct DETR study."""
import pytest

from bench.issue401.detr import FX, STACK
from bench.issue430.direct import DIRECT, STUDY


def test_direct_requires_one_native_stack_without_staging():
    name = "pixels/0"
    calls = 24
    wires = STUDY.wires(name)
    assert wires[DIRECT] == wires[FX] == 13484628
    stats = dict(native_executions=calls, folded_executions=calls, replaced_regions=1,
                 plan_compiles=1, staging_decisions={}, staging_bytes=0, fallbacks={},
                 direct_stack_payload_bytes=13484628*calls, direct_stack_zero_bytes=42645336*calls,
                 transfer_resources=dict(requests=0, peak_live_staging_bytes=0,
                                         retained_allocated_bytes=0, retained_reserved_bytes=0))
    graph = "torch.ops.reloc_torch.stack_transfer.default([a,b])"
    STUDY.verify_rewrite(name, DIRECT, graph, stats)
    for key, value in [("native_executions", 23), ("direct_stack_payload_bytes", wires[STACK]*calls),
                       ("direct_stack_zero_bytes", 0), ("staging_bytes", 1),
                       ("fallbacks", {"invalid": 1}),
                       ("transfer_resources", dict(stats["transfer_resources"], requests=1))]:
        with pytest.raises(ValueError):
            STUDY.verify_rewrite(name, DIRECT, graph, dict(stats, **{key: value}))
    with pytest.raises(ValueError):
        STUDY.verify_rewrite(name, DIRECT, graph + ".reloc_torch.transfer.default()", stats)


def test_geometry_study_rejects_wrong_execution():
    from bench.issue430.geometry import BOTH, C2, C3, STUDY, expected_plan

    name = "pixels/0"
    assert STUDY.wires(name)[BOTH] == 13484628
    shapes = ((1333, 512), (331, 1333))
    plan = dict(copy_modes=["2d", "2d"], copy_calls=2, fill_modes=["2d", "2d"], zero_bytes=29160708)
    assert expected_plan(BOTH, shapes) == plan
    assert expected_plan(C2, shapes)["copy_calls"] == 6
    assert expected_plan(C3, shapes)["zero_bytes"] == 42645336
    assert expected_plan(BOTH, ((7, 8), (7, 8)))["fill_modes"] == []
    assert expected_plan(BOTH, ((7, 8), (3, 4)))["copy_modes"] == ["contiguous", "3d"]
    stats = dict(native_executions=24, folded_executions=24, replaced_regions=1,
                 plan_compiles=1, staging_decisions={}, staging_bytes=0, fallbacks={},
                 direct_stack_payload_bytes=13484628*24, direct_stack_zero_bytes=29160708*24,
                 direct_stack_last=plan, transfer_resources=dict(requests=0, peak_live_staging_bytes=0,
                                                                retained_allocated_bytes=0, retained_reserved_bytes=0))
    graph = "torch.ops.reloc_torch.stack_transfer.default([a,b])"
    STUDY.verify_rewrite(name, BOTH, graph, stats)
    for bad in (dict(direct_stack_zero_bytes=42645336*24), dict(direct_stack_last=dict(plan, copy_calls=6))):
        with pytest.raises(ValueError):
            STUDY.verify_rewrite(name, BOTH, graph, {**stats, **bad})
