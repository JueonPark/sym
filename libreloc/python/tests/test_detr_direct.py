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
