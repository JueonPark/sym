"""A/A noise and replay integrity for the #430 DETR reference."""
import json

import pytest

from bench.issue401.detr import FX, SEPARATE, STACK
from bench.issue401.graph_study import ROUNDS, WARMUPS
from bench.issue401.protocol import round_seed
from bench.issue430.baseline import REPEAT, STUDY, paired_gains


def test_paired_gains_use_process_pairs_and_both_noise_directions():
    # The ratio of pooled medians would give 10%, not the paired 2%.
    reference = [100, 100, 100, 1000, 1000, 1000, 1000]
    repeat = [100, 102, 97, 900, 980, 1030, 970]
    result = paired_gains(reference, repeat)
    assert result["median_pct"] == pytest.approx(2)
    assert result["faster_processes"] == 4
    assert result["absolute_ge_2pct"] == 6
    assert result["absolute_ge_3pct"] == 4
    lo, hi = result["ci95_pct"]
    assert lo < 0 < hi
    assert paired_gains(reference, repeat) == result
    with pytest.raises(ValueError):
        paired_gains(reference, repeat[:-1])


def case():
    arms = [FX, REPEAT, SEPARATE, STACK, "eager"]
    calls = 1 + WARMUPS + STUDY.samples
    graphs = {}
    for arm in arms[:-1]:
        stats, after = {}, "original"
        if arm in (SEPARATE, STACK):
            n = 1 if arm == STACK else 2
            after = ("reloc_torch.stack_transfer.default" if n == 1 else
                     "torch.stack(reloc_torch.transfer.default, reloc_torch.transfer.default)")
            stats = dict(replaced_regions=n, plan_compiles=n, native_executions=n*calls,
                         folded_executions=n*calls, fallbacks={}, staging_bytes=42645336*calls,
                         staging_decisions={"pageable:unconfigured_threshold": 2*calls},
                         transfer_resources=dict(requests=48, peak_live_staging_bytes=16000000,
                                                 retained_allocated_bytes=8000000,
                                                 retained_reserved_bytes=0, failures=0))
        graphs[arm] = dict(path=FX if arm == REPEAT else arm, before="original", after=after, stats=stats)
    block = dict(zip(arms, [100, 100, 450, 400, 160]))
    return dict(graphs=graphs, decision=None, selection_us=0, first_us=block,
                peak_cuda_bytes=dict.fromkeys(arms, 1000),
                samples=[block.copy() for _ in range(STUDY.samples)])


def test_independent_intact_controls_and_staging():
    name = "pixels/0"
    assert STUDY.wires(name) == {FX: 13484628, REPEAT: 13484628, STACK: 42645336, SEPARATE: 42645336}
    STUDY.verify(name, case(), None)
    for key, value in [("after", "changed"), ("path", STACK), ("stats", {"native_executions": 1})]:
        data = case()
        data["graphs"][REPEAT][key] = value
        with pytest.raises(ValueError):
            STUDY.verify(name, data, None)
    for key, value in [("requests", 47), ("retained_reserved_bytes", 9000000),
                       ("peak_live_staging_bytes", (32 << 20) + 1),
                       ("retained_allocated_bytes", 16000001), ("failures", 1)]:
        data = case()
        data["graphs"][STACK]["stats"]["transfer_resources"][key] = value
        with pytest.raises(ValueError):
            STUDY.verify(name, data, None)
    data = case()
    del data["samples"][0][REPEAT]
    with pytest.raises(ValueError):
        STUDY.verify(name, data, None)


def test_baseline_replay_checks_processes_and_tails(tmp_path):
    for i in range(ROUNDS):
        cases = {name: case() for name in STUDY.schedule("validation")}
        for c in cases.values():
            c["samples"][-2][REPEAT] = 120
            c["samples"][-1][REPEAT] = 200
        data = dict(split="validation", index=i, seed=round_seed("validation", i), id=str(i),
                    identity=dict(execution=STUDY.execution), cases=cases)
        file = tmp_path / f"validation-{i}.json"
        file.write_text(json.dumps(data))
    report = STUDY.replay(tmp_path)["cases"]
    assert len(report) == 6
    assert report["pixels/0"][REPEAT]["p95_us"] == [120] * ROUNDS
    assert report["request/2"][STACK]["gain"]["median_pct"] == -300
    assert report["request/1"][FX]["payload_bytes"] == 15020244
    data["id"] = "0"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate process"):
        STUDY.replay(tmp_path)


def test_no_selection_or_substituted_duplicate():
    data = case()
    data["decision"] = {"selected_id": FX}
    with pytest.raises(ValueError, match="wrong decision"):
        STUDY.verify("pixels/1", data, None)
    data = case()
    del data["graphs"][REPEAT]
    with pytest.raises(ValueError, match="compiled arms"):
        STUDY.verify("pixels/1", data, None)
