"""Wire-v5 decoding and feasibility run on CPU without Torch or CUDA."""
import hashlib
import struct

import pytest

import pyreloc
from reloc_torch.compiler import CompilerClient
from reloc_torch.d2h import D2HPolicy, admit, choose
from reloc_torch.artifact import UnsupportedRecipe
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import D2HByteRecipe


def blob(shape=(2, 17), scale=127, original=5):
    return struct.pack(f"<4s11I{len(shape)}q", b"RPLN", 5, 0, scale, original,
                       len(shape), *range(6), *shape)


def test_decode_and_describe_match_exported_plan():
    recipe = D2HByteRecipe((2, 17), 127, 5)
    artifact = CompilerClient.from_environment().compile(recipe)
    assert artifact.plan == blob()
    plan = pyreloc.load_d2h_plan(artifact.plan)
    assert tuple(plan.shape) == recipe.shape
    assert (plan.scale, plan.original_cut, plan.elements) == (127, 5, 34)
    assert tuple(plan.cuts) == tuple(range(6))
    assert list(plan.stages) == ["widen_f32", "clamp_unit", "scale", "round_even", "to_uint8"]
    with pytest.raises(AttributeError):
        plan.scale = 255

    full = plan.describe(triton=True, max_device_bytes=170, max_pinned_bytes=136)
    assert len(full) == len({row["id"] for row in full}) == 14
    assert all(row["reason"] is None for row in full)
    assert [r["provider"] for r in full] == ["torch"] * 12 + ["triton"] * 2
    assert [r["fused"] for r in full] == [False] * 12 + [True] * 2
    assert [r["pinned"] for r in full] == [False, True] * 7
    assert all(r["revision"] == 1 for r in full)
    assert full[-1]["id"] == "triton_pack.v1@5/pinned"
    assert [r["expected_bytes"] for r in full[::2]] == [68, 136, 136, 136, 136, 34, 34]
    assert [r["device_bytes"] for r in full[::2]] == [0, 136, 136, 136, 136, 170, 34]
    assert [r["pinned_bytes"] for r in full[1::2]] == [68, 136, 136, 136, 136, 34, 34]
    assert [r["gpu_launches"] for r in full[::2]] == [0, 1, 2, 3, 4, 5, 1]
    assert [r["cpu_passes"] for r in full[::2]] == [5, 4, 3, 2, 1, 0, 0]
    assert full[-1]["implementation"] == "triton_pack"
    assert full[-1]["gpu_bytes_per_element"] == 3
    assert full[-1]["cpu_bytes_per_element"] == 2
    assert full[-2]["cpu_bytes_per_element"] == 0
    assert full[-3]["gpu_bytes_per_element"] == 35
    assert full[-3]["cpu_bytes_per_element"] == 2

    limited = plan.describe(triton=False, max_device_bytes=136, max_pinned_bytes=0)
    assert [r["id"] for r in limited] == [r["id"] for r in full]
    assert [r["cut"] for r in limited if r["reason"] is None] == list(range(5))
    assert limited[10]["reason"] == "device_scratch"
    assert limited[12]["reason"] == "triton_unavailable"
    assert limited[13]["reason"] == "pinned_budget"
    _, rows = choose(artifact, D2HPolicy(max_device_bytes=136), triton=False)
    for actual, candidate in zip(rows, limited, strict=True):
        assert all(actual[key] == candidate[key] for key in
                   ("cut", "implementation", "expected_bytes", "device_bytes",
                    "pinned_bytes", "wire_dtype", "reason"))

    selected, rows = choose(artifact, D2HPolicy(force_cut=5, max_device_bytes=34,
                                               allow_triton=False), triton=True)
    assert selected is None
    assert all(row["reason"] for row in rows)
    assert rows[-2]["reason"] == "triton_unavailable"
    selected, _ = choose(artifact, D2HPolicy(max_device_bytes=2**80, max_pinned_bytes=2**80),
                         triton=True, pinning="pinned")
    assert selected["implementation"] == "triton_pack"


def test_forcing_cannot_override_resources_or_index_limits():
    plan = pyreloc.load_d2h_plan(blob())
    rows = plan.describe(triton=True, force_cut=5, max_device_bytes=33)
    assert all(r["reason"] for r in rows)
    assert rows[0]["reason"] == "forced_other_cut"
    assert rows[-2]["reason"] == "device_scratch"
    rows = plan.describe(triton=True, pinning="pinned", max_pinned_bytes=34, force_cut=5)
    assert [r["pinned_bytes"] for r in rows if not r["reason"]] == [34, 34]
    rows = plan.describe(triton=True, max_pinned_bytes=136, min_pinned_bytes=68)
    assert rows[1]["reason"] is None
    assert rows[-1]["reason"] == "pinning_policy"
    for n, reason in [(2**31 - 1, None), (2**31, "kernel_index_range")]:
        plan = pyreloc.load_d2h_plan(blob((n,)))
        rows = plan.describe(triton=True, max_device_bytes=n, force_cut=5)
        assert rows[-2]["reason"] == reason
    with pytest.raises(ValueError):
        plan.describe(triton=True, force_cut=6)
    with pytest.raises(ValueError):
        plan.describe(triton=True, pinning="sometimes")


def test_decoder_rejects_invalid_header_cuts_length_and_footprint():
    valid = blob()
    bad = [valid[:i] for i in range(len(valid))]
    bad += [valid + b"?", blob(()), blob((1,) * 65), blob((0,)), blob((-1,)),
            blob((2**30, 2**31)), blob(scale=0), blob(scale=256), blob(original=6)]
    for offset in (0, 4, 8, 20, 24, 28, 32, 36, 40, 44):
        bad.append(valid[:offset] + b"\xff" * 4 + valid[offset + 4:])
    for data in bad:
        with pytest.raises(pyreloc.DecodeError):
            pyreloc.load_d2h_plan(data)


def test_admission_keeps_recipe_order_and_hash_checks():
    recipe = D2HByteRecipe((2, 17), 127, 5)
    artifact = CompilerClient.from_environment().compile(recipe)
    mlir = emit_mlir(recipe).encode()
    manifest = artifact.manifest
    for key, value in [("input_sha256", "0" * 64), ("plan_sha256", "0" * 64),
                       ("cuts", list(reversed(manifest["cuts"]))),
                       ("stages", list(reversed(manifest["stages"])))]:
        with pytest.raises(UnsupportedRecipe):
            admit(recipe, mlir, artifact.plan, dict(manifest, **{key: value}))
    other = blob(original=0)
    with pytest.raises(UnsupportedRecipe):
        admit(recipe, mlir, other, dict(manifest, original_cut=0,
                                       plan_sha256=hashlib.sha256(other).hexdigest()))
