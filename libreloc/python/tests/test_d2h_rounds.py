"""Recompute one synthetic case without a running compiler or CUDA."""
import struct

import pyreloc
import pytest

from bench.issue401.protocol import SAMPLES, EXECUTION
from reloc_torch.d2h_profile import BASELINE, descriptors


def sample(index=0):
    blob = struct.pack("<4s11I3q", b"RPLN", 5, 0, 127, 0, 3, *range(6), 3, 32, 32)
    arms = descriptors(pyreloc.load_d2h_plan(blob))
    for row, arm in arms.items():
        if row != BASELINE:
            arm.update(observed_bytes_per_call=arm["expected_bytes"], executions=SAMPLES+2,
                       dispatches={arm["implementation"]: SAMPLES+2}, fallbacks={})
        us = 150 if row == BASELINE else 40 if row == "triton_pack.v1@5/pageable" else 80
        arm.update(first_us=us+1000, setup_us=5, warm_us=[us+index]*SAMPLES,
                   first_peak_bytes=0, warm_peak_bytes=0)
    return dict(shape=[3, 32, 32], strides=[1024, 32, 1], scale=127, original_cut=0,
                threads=8, graph="graph", plan_hex=blob.hex(), arms=arms,
                order=[sorted(arms) for _ in range(SAMPLES + 1)])


def test_case_collapses_one_median_per_process_and_separates_budgets():
    from bench.issue401.analyze import aggregate, compare
    from reloc_torch.d2h_profile import D2HProfile
    case = aggregate([sample(i) for i in range(7)])
    assert case["rows"][BASELINE]["warm"] == list(range(150, 157))
    assert case["rows"][BASELINE]["cold"] == [1155] * 7
    target = {"gpu": "mock"}
    profile = D2HProfile.build(target=target, execution=EXECUTION,
                               provenance={"rounds": list("abcdefg")}, cases=[case])
    full, limited = compare(profile, case, target, "warm")
    assert len(full["eligible"]) == 14 and len(limited["eligible"]) == 5
    assert full["best_path"] == "triton_pack.v1@5/pageable"
    assert full["decision"]["action"] == "choose"
    assert full["loss_us"] == 0
    assert full["best_path"] not in limited["eligible"]
    held, _ = compare(profile, case, {"gpu": "unseen"}, "warm")
    assert held["decision"]["reason"] == "baseline_cost_unknown"
    assert held["loss_us"] == 110


@pytest.mark.parametrize("field", ["graph", "order", "observed_bytes_per_call", "warm_us"])
def test_round_mismatch_fails_closed(field):
    from bench.issue401.analyze import aggregate
    rounds = [sample(i) for i in range(7)]
    if field in ("graph", "order"):
        rounds[-1][field] = "different"
    else:
        rounds[-1]["arms"]["triton_pack.v1@5/pageable"][field] = 0
    with pytest.raises(ValueError):
        aggregate(rounds)


def test_summary_counts_abstentions_and_nearest_rank_tail():
    from bench.issue401.analyze import summarize
    rows = [dict(regret_pct=i, loss_us=2*i, heuristic_path_regret_pct=0, best_path="row",
                 decision=dict(action="keep_fx", reason="baseline_cost_unknown",
                               baseline={"status": "unknown"})) for i in range(20)]
    summary = summarize(rows)
    assert summary["baseline_coverage"] == 0 and summary["cases"] == 20
    assert summary["reasons"] == {"baseline_cost_unknown": 20}
    assert summary["regret_pct"] == {"median": 9.5, "p95": 18, "max": 19}
    assert summary["loss_us"]["max"] == 38


def test_fit_rejects_repeated_workers_and_target_drift(tmp_path, monkeypatch):
    import json
    from bench.issue401 import analyze
    from bench.issue401.protocol import ROUNDS, SEED

    monkeypatch.setattr(analyze, "cases", lambda split: [((3, 32, 32), 127, 0, 8)])

    def write(i, machine="A", previous=False):
        data = dict(format="sym.d2h-round/1", revision="rev", split="fit",
                    round_id=f"round-{i-1 if previous else i}", index=i, seed=SEED+i,
                    targets={"8": dict(torch_threads=8, gpu=machine)}, execution=EXECUTION,
                    cases=[sample(i)])
        (tmp_path / f"fit-{i}.json").write_text(json.dumps(data))

    for i in range(ROUNDS):
        write(i)
    profile = analyze.fit(tmp_path)
    assert len(profile.to_dict()["provenance"]["sha256"]) == ROUNDS
    write(1, previous=True)
    with pytest.raises(ValueError, match="repeated round"):
        analyze.fit(tmp_path)
    write(1, machine="B")
    with pytest.raises(ValueError, match="inconsistent machine"):
        analyze.fit(tmp_path)


def test_mislabeled_validation_shape_cannot_match_a_fit_plan():
    from bench.issue401.analyze import aggregate
    rounds = [dict(sample(i), shape=[3, 16, 64], strides=[1024, 64, 1]) for i in range(7)]
    with pytest.raises(ValueError, match="plan"):
        aggregate(rounds)


def test_replayed_shadow_rejects_duplicate_ids_and_stale_exclusions():
    import hashlib
    from copy import deepcopy

    from bench.issue401.analyze import aggregate, compare
    from bench.issue401.shadow_report import check_prediction
    from reloc_torch.d2h_profile import D2HProfile, digest

    case = aggregate([sample(i) for i in range(7)])
    target = {"gpu": "mock"}
    profile = D2HProfile.build(target=target, execution=EXECUTION, cases=[case],
                               provenance={"rounds": list("abcdefg")})
    _, limited = compare(profile, case, target, "warm")
    decision = dict(decision_id="unique", phase="compile", graph=case["graph"],
                    plan_sha256=hashlib.sha256(bytes.fromhex(case["plan_hex"])).hexdigest(),
                    shape=case["shape"], scale=case["scale"], original_cut=case["original_cut"],
                    artifact_cache="miss", decision_cache="disabled", state="warm",
                    target=digest(target), execution=digest([digest(EXECUTION), "warm"]),
                    heuristic={"id": limited["heuristic"]}, proposal=deepcopy(limited["decision"]),
                    profile_sha256=profile.sha256, profile_status="matched")
    ids = set()
    check_prediction(decision, limited, case, target, profile, ids)
    with pytest.raises(ValueError, match="ID"):
        check_prediction(decision, limited, case, target, profile, ids)
    decision["proposal"]["rows"][0]["exclusion"] = "invalid"
    with pytest.raises(ValueError, match="reproduced"):
        check_prediction(decision, limited, case, target, profile, set())
