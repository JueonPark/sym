"""Offline checks for the CogVideoX row-scale comparison."""
import pytest

from bench.issue401 import row_scale as study


def test_costs_are_scoped_to_the_weight_consumer_and_target():
    identity = {"target": "local", "revision": "source"}
    name = "restore/ff.net.0.proj"
    evidence = study.evidence_for(name, identity, "fit", {study.FX: [100, 110], study.SYM: [50, 55]})
    assert study.choose(name, identity, evidence)["selected_id"] == study.SYM
    for case, target in (("project/ff.net.0.proj", identity), ("restore/ff.net.2", identity),
                         (name, dict(identity, target="different"))):
        decision = study.choose(case, target, evidence)
        assert decision["selected_id"] == study.FX
        assert decision["reason"] == "baseline_cost_unknown"
    close = study.evidence_for(name, identity, "fit", {study.FX: [100, 110], study.SYM: [70, 90]})
    assert study.choose(name, identity, close)["reason"] == "insufficient_gain"


def test_completed_graph_replay_rejects_wrong_row_bytes_and_fallbacks():
    calls = 1 + study.WARMUPS + study.SAMPLES
    observed = dict(dispatches={"cpu_stages_cuda_stages@0": calls}, fallbacks={},
                    typed_payload_bytes=calls * (7680 * 1920 + 7680 * 4),
                    row_scale_kernel_launches=calls, row_scale_copy_calls=2*calls,
                    row_scale_scratch_peak_bytes=16 << 20, replaced_regions=1, plan_compiles=1,
                    folded_executions=calls, native_executions=calls)
    study.check_dispatch("project/ff.net.0.proj", observed)
    for change in (dict(dispatches={"cpu_reference": calls}), dict(typed_payload_bytes=0),
                   dict(fallbacks={"row_scale_busy": 1}), dict(folded_executions=calls-1),
                   dict(row_scale_copy_calls=calls), dict(row_scale_scratch_peak_bytes=65 << 20)):
        with pytest.raises(ValueError):
            study.check_dispatch("project/ff.net.0.proj", dict(observed, **change))


def test_missing_evidence_counts_as_a_measured_keep():
    block = {study.FX: 100, study.SYM: 80, "auto": 110, "eager": 120}
    cases = [dict(samples=[dict(block) for _ in range(study.SAMPLES)], selection_us=40)
             for _ in range(study.ROUNDS)]
    result = study.compare(cases, study.FX)
    assert result["best"] == study.SYM
    assert result["loss_us"] == 30
    assert result["regret_pct"] == pytest.approx(37.5)
    assert result["path_regret_pct"] == pytest.approx(25)
    assert result["amortized_regret_pct"] == pytest.approx(38.75)
    for invalid in (0, float("nan"), float("inf")):
        cases[0]["samples"][0]["auto"] = invalid
        with pytest.raises(ValueError):
            study.compare(cases, study.FX)


def test_replay_checks_the_consumer_and_the_intact_arm():
    original = "weight = q.to('cuda:0').half()"
    rewritten = "weight = torch.ops.reloc_torch.typed_transfer.default(q)"
    graphs = {study.FX: dict(before=original, after=original, path=study.FX, stats={}),
              study.SYM: dict(before=original, after=rewritten, path=study.SYM, stats={})}
    study.check_graphs("restore/ff.net.2", graphs, None)
    with pytest.raises(ValueError):
        study.check_graphs("project/ff.net.2", graphs, None)
    graphs["auto"] = dict(graphs[study.FX], after=rewritten)
    with pytest.raises(ValueError):
        study.check_graphs("restore/ff.net.2", graphs, {"selected_id": study.FX})
    graphs["auto"] = dict(graphs[study.FX])
    study.check_graphs("restore/ff.net.2", graphs, {"selected_id": study.FX})
    with pytest.raises(ValueError):
        study.check_graphs("restore/ff.net.2", graphs, {"selected_id": study.SYM})
