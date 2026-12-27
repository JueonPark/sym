"""Offline checks for frozen D2H calibration and completed-call profiles."""
import math

import pytest


def test_frozen_splits_separate_shapes_and_contexts():
    from bench.issue401.protocol import cases
    from bench.issue401.replay import CAP_MIB

    fit, valid, test = (set(cases(split)) for split in ("fit", "validation", "test"))
    assert not fit & valid and not fit & test and not valid & test
    assert not set(CAP_MIB) & {c[0] for c in fit | valid | test}
    for split in (fit, valid, test):
        assert {c[1:3] for c in split} == {(127, 0), (255, 0), (127, 5), (255, 5)}
    sizes = [math.prod(c[0]) * 4 for c in fit]
    assert min(sizes) < 1 << 20 < max(sizes)
    assert {c[0] for c in test}.isdisjoint(c[0] for c in fit | valid)
    assert {c[3] for c in test} - {c[3] for c in fit | valid}
    with pytest.raises(ValueError):
        list(cases("other"))


def plan(shape=(3, 32, 32), scale=127, original=0):
    import struct
    return struct.pack(f"<4s11I{len(shape)}q", b"RPLN", 5, 0, scale, original,
                       len(shape), *range(6), *shape)


def example():
    from reloc_torch.d2h_profile import D2HProfile, descriptors
    import pyreloc

    program = pyreloc.load_d2h_plan(plan())
    rows = descriptors(program)
    for name, row in rows.items():
        value = 100 if name == "intact_fx" else 60
        row["cold"] = [value * 3 + i for i in range(7)]
        row["warm"] = [value + i for i in range(7)]
    record = dict(plan_hex=plan().hex(), graph="g", shape=[3, 32, 32], strides=[1024, 32, 1],
                  scale=127, original_cut=0, rows=rows)
    return D2HProfile.build(target={"gpu": "mock"}, execution={"backend": "test"},
                            provenance={"rounds": [str(i) for i in range(7)]}, cases=[record])


def test_profile_matches_completed_rounds_and_paired_bounds(tmp_path):
    from reloc_torch.d2h_profile import D2HProfile
    import pyreloc
    profile = example()
    path = tmp_path / "profile.json"
    profile.save(path)
    loaded = D2HProfile.load(path, sha256=profile.sha256)
    program = pyreloc.load_d2h_plan(plan())
    ctx, evidence = loaded.lookup(program, graph="g", target={"gpu": "mock"},
                                  execution={"backend": "test"}, state="warm")
    assert len(evidence) == 15
    baseline = pyreloc.estimate(ctx, "intact_fx", evidence)
    assert (baseline["lower_us"], baseline["median_us"], baseline["upper_us"]) == (100, 103, 106)
    result = pyreloc.select(program, ctx, evidence, triton=True)
    assert result["comparison"]["paired"]
    assert result["comparison"]["saving_lower_us"] == 40
    ctx, evidence = loaded.lookup(program, graph="g", target={"gpu": "mock"},
                                  execution={"backend": "test"}, state="cold")
    assert pyreloc.estimate(ctx, "intact_fx", evidence)["median_us"] == 303
    with pytest.raises(ValueError):
        D2HProfile.load(path, sha256="0" * 64)


def test_no_cross_context_or_unqualified_shape_transfer():
    import pyreloc
    profile = example()
    base = dict(program=pyreloc.load_d2h_plan(plan()), graph="g", target={"gpu": "mock"},
                execution={"backend": "test"}, state="warm")
    for change in (dict(graph="other"), dict(target={"gpu": "second"}),
                   dict(execution={"backend": "other"}), dict(state="growth"),
                   dict(program=pyreloc.load_d2h_plan(plan(shape=(3, 16, 64)))),
                   dict(program=pyreloc.load_d2h_plan(plan(original=5))),
                   dict(program=pyreloc.load_d2h_plan(plan(scale=255)))):
        ctx, evidence = profile.lookup(**(base | change))
        assert not evidence
        assert pyreloc.estimate(ctx, "intact_fx", evidence)["status"] == "unknown"


def test_profile_rejects_mixed_rounds_or_mislabeled_rows():
    from reloc_torch.d2h_profile import D2HProfile
    for key, value in (("warm", [1] * 6), ("cold", [float("inf")] * 7),
                       ("expected_bytes", 45), ("pinned_bytes", 1)):
        data = example().to_dict()
        data["cases"][0]["rows"]["torch_stages.v1@0/pageable"][key] = value
        with pytest.raises(ValueError):
            D2HProfile.from_dict(data)
    data = example().to_dict()
    data["provenance"]["rounds"][1] = data["provenance"]["rounds"][0]
    with pytest.raises(ValueError):
        D2HProfile.from_dict(data)
