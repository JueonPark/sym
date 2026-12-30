"""Frozen COCO cases and paired decisions for the #430 search."""
import pytest

from bench.issue401.detr import FX, PAIRS, SEPARATE, STACK
from bench.issue401.graph_study import REPEAT
from bench.issue430.search import DETECT, HOLDOUT, PAIR_LIST, STUDY, describe, qualify


def test_search_matrix_and_image_isolation():
    assert PAIR_LIST[:3] == tuple(PAIRS.values())
    assert PAIR_LIST[3] == (PAIRS[0][0][::-1], *PAIRS[0][:0:-1])
    assert len(PAIR_LIST) == 20 and HOLDOUT == 12
    used = {x for ids, *_ in PAIR_LIST[:HOLDOUT] for x in ids}
    held = [x for ids, *_ in PAIR_LIST[HOLDOUT:] for x in ids]
    assert len(set(held)) == 16 and used.isdisjoint(held)
    cases = STUDY.schedule("validation")
    assert len(cases) == 40 + 2*len(DETECT)
    for i, pair in enumerate(PAIR_LIST):
        for pinned in (False, True):
            name = f"pixels/{2*i+int(pinned)}"
            desc = describe(name)
            assert desc["pair"] == i and desc["pinned"] == pinned
            assert desc["held_out"] == (i >= HOLDOUT)
            assert cases[name] == pair
            assert (name.replace("pixels", "request") in cases) == (i in DETECT)
            assert set(STUDY.wires(name)) == {FX, REPEAT, STACK, SEPARATE, *STUDY.modes}
            assert STUDY.wires(name)[STACK] == desc["output_bytes"]
    assert describe("pixels/26")["padding_pct"] == 0
    assert describe("pixels/0")["padding_pct"] > 65


def test_paired_gates_require_both_controls_and_separate_detection():
    def times(v, tail=120):
        return dict(p50_us=[v]*7, p95_us=[tail]*7)

    a = times(100)
    assert qualify(a, a, times(97.5), detector=False)["thresholds"] == [2]
    assert qualify(a, a, times(96), detector=False)["thresholds"] == [2, 3]
    assert not qualify(a, times(97), times(96), detector=False)["thresholds"]
    noisy = dict(times(95), p50_us=[95, 95, 95, 95, 110, 110, 110])
    assert not qualify(a, a, noisy, detector=False)["thresholds"]
    assert qualify(a, a, times(100.5), detector=True)["noninferior"]
    assert not qualify(a, a, times(102), detector=True)["noninferior"]
    assert not qualify(a, a, times(99, 125), detector=True)["noninferior"]
    with pytest.raises(ValueError):
        qualify(a, a, dict(times(96), p50_us=[96]*6), detector=False)
