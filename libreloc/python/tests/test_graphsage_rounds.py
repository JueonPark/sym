"""Reject evidence pooled across GraphSAGE endpoints or neighborhood sizes."""
import pytest


def test_only_lookup_costs_match_the_measured_batch():
    from bench.issue401.graphsage import STUDY, FX, INDEXED
    name = "lookup/0"
    costs = STUDY.evidence_for(name, {}, "measured", {FX: [120], INDEXED: [50]})
    assert STUDY.choose(name, {}, costs)["selected_id"] == INDEXED
    for unseen in ("request/0", "lookup/18", "request/15"):
        decision = STUDY.choose(unseen, {}, costs)
        assert decision["selected_id"] == FX and decision["reason"] == "baseline_cost_unknown"
    assert STUDY.wires(name)[INDEXED] == 122177 * 100 * 2
    assert STUDY.wires("request/0")[INDEXED] == 122177 * 100 * 2 + 2921072


def test_indexed_transfer_requires_real_execution_and_retained_aggregation():
    from bench.issue401.graphsage import STUDY, INDEXED
    from bench.issue401.graph_study import SAMPLES, WARMUPS
    calls = SAMPLES + WARMUPS + 1
    stats = dict(dispatches={"cpu_reference": calls}, folded_executions=calls, native_executions=calls,
                 replaced_regions=1, plan_compiles=1, fallbacks={}, typed_payload_bytes=122177*200*calls)
    after = "torch.ops.reloc_torch.index_select_transfer.default(...); l_edges_.cuda(); degree.index_add_(...)"
    STUDY.verify_rewrite("request/0", INDEXED, after, stats)
    for graph in (after.replace("index_select_transfer", "typed_transfer"),
                  after.replace("index_add_", "removed")):
        with pytest.raises(ValueError):
            STUDY.verify_rewrite("request/0", INDEXED, graph, stats)
    for change in (dict(folded_executions=0), dict(fallbacks={"guard": 1}),
                   dict(typed_payload_bytes=stats["typed_payload_bytes"]+2921072*calls)):
        with pytest.raises(ValueError):
            STUDY.verify_rewrite("request/0", INDEXED, after, dict(stats, **change))
