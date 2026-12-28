"""CPU checks for the equal-wire typed dispatch experiment."""
import pytest


def test_replay_distinguishes_equal_wire_paths_and_counts_parameter_uploads():
    from bench.issue401.typed_dispatch import check_sample, FUSED, STAGED, CPU

    sample = dict(id=FUSED, wire=256, payload=320, prepare_us=5, total_us=50)
    check_sample(sample, FUSED, (16, 16))
    check_sample(dict(sample, id=CPU, wire=1024, payload=1024), CPU, (16, 16))
    for change in (dict(id=STAGED), dict(wire=320), dict(payload=256),
                   dict(prepare_us=51), dict(total_us=float("nan"))):
        with pytest.raises(ValueError):
            check_sample(dict(sample, **change), FUSED, (16, 16))


def test_total_regret_keeps_abstentions_and_measures_the_automatic_call():
    from bench.issue401.typed_dispatch import CPU, STAGED, FUSED, SAMPLES, validate, evaluate

    def sample(row, total):
        return dict(id=row, reason="explicit_selection", wire=1024 if row == CPU else 256,
                    payload=1024 if row == CPU else 320, total_us=total, prepare_us=10)

    block = {CPU: sample(CPU, 100), FUSED: sample(FUSED, 50), STAGED: sample(STAGED, 80),
             "auto": dict(sample(CPU, 110), reason="baseline_cost_unknown")}
    decision = dict(selected_id=CPU, reason="baseline_cost_unknown")
    process = dict(cases={"16x16": [block]*(SAMPLES+1)})
    result = evaluate(validate([process], (16, 16), decision), decision)
    assert result["path_regret_pct"] == 100
    assert result["regret_pct"] == pytest.approx(120)
    assert result["loss_us"] == 60
    del block[STAGED]
    with pytest.raises(ValueError, match="incomplete"):
        validate([process], (16, 16), decision)
