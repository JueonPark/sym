"""Static window regions from MLIR through native host execution."""
import copy
import hashlib
import struct

import numpy as np
import pytest

import pyreloc
from reloc_torch.compiler import CompilerClient, UnsupportedRecipe
from reloc_torch.window_artifact import admit_windows
from typed_support import reloc_export_executable


IR = b"""func.func @windows(%x: !sym.tensor<[11, 6], f32>, %y: !sym.tensor<[7], f32>)
    -> (!sym.tensor<[6], f32>, !sym.tensor<[6, 4], f32>, !sym.tensor<[2, 6], f32>) {
  %0 = reloc.window %x axis 0 start 1 count 4 step 2 : !sym.tensor<[11, 6], f32> -> !sym.tensor<[4, 6], f32>
  %1 = reloc.transpose %0 perm [1, 0] : !sym.tensor<[4, 6], f32> -> !sym.tensor<[6, 4], f32>
  %2 = reloc.window %y axis 0 start 1 count 3 step 2 : !sym.tensor<[7], f32> -> !sym.tensor<[3], f32>
  %3 = reloc.pad %2 axis 0 lo 2 hi 1 value (1.5 : f32) : !sym.tensor<[3], f32> -> !sym.tensor<[6], f32>
  %4 = reloc.cast %3 policy ieee_rne : !sym.tensor<[6], f32> -> !sym.tensor<[6], f16>
  %5 = reloc.cast %4 policy exact : !sym.tensor<[6], f16> -> !sym.tensor<[6], f32>
  %6 = reloc.window %x axis 0 start 4 count 2 step 1 : !sym.tensor<[11, 6], f32> -> !sym.tensor<[2, 6], f32>
  return %5, %1, %6 : !sym.tensor<[6], f32>, !sym.tensor<[6, 4], f32>, !sym.tensor<[2, 6], f32>
}"""


@pytest.fixture(scope="module")
def program():
    return CompilerClient(reloc_export_executable()).compile_windows(IR)


def buffers():
    return [np.arange(66, dtype="f").reshape(11, 6), np.arange(7, dtype="f") / 3], [
        np.full(shape, -99, dtype="f") for shape in ((6,), (6, 4), (2, 6))]


@pytest.mark.parametrize("canonicalize", [True, False])
def test_return_order_shared_source_and_cast_order(canonicalize):
    client = CompilerClient(reloc_export_executable(), canonicalize=canonicalize)
    artifact = client.compile_windows(IR)
    assert client.compile_windows(IR) is artifact
    assert artifact.manifest["wire_version"] == 3
    assert [r["input"] for r in artifact.manifest["results"]] == [1, 0, 0]
    assert [r["base"] for r in artifact.manifest["results"]] == [1, 6, 24]
    loaded = admit_windows(IR, artifact.plan, artifact.manifest)
    inputs, outputs = buffers()
    x, y = inputs
    for delta in (0, 17):
        x += delta
        y += delta
        loaded.execute(inputs, outputs)
        expected = np.pad(y[1::2], (2, 1), constant_values=1.5).astype("e").astype("f")
        np.testing.assert_array_equal(outputs[0], expected)
        np.testing.assert_array_equal(outputs[1], x[1:-2:2].T)
        np.testing.assert_array_equal(outputs[2], x[4:6])


def test_reject_before_any_writes(program):
    inputs, outputs = buffers()
    for bad in (inputs[0][:2], outputs[1].reshape(4, 6)[:2], outputs[2][:1],
                outputs[2].view("i"), outputs[2][:, ::-1]):
        with pytest.raises(ValueError):
            program.execute(inputs, [*outputs[:2], bad])
        assert all((a == -99).all() for a in outputs)
    outputs[2].flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        program.execute(inputs, outputs)
    with pytest.raises(ValueError):
        program.execute(inputs[:1], outputs)


def test_artifact_identity_and_validation(program):
    with pytest.raises(RuntimeError):
        admit_windows(IR + b" ", program.plan, program.manifest)
    with pytest.raises(RuntimeError):
        admit_windows(IR, program.plan[:-1], program.manifest)
    for field, value in (("base", 2), ("input", True), ("shape", [2, 3])):
        meta = copy.deepcopy(program.manifest)
        meta["results"][0][field] = value
        with pytest.raises(RuntimeError):
            admit_windows(IR, program.plan, meta)
    changed = CompilerClient(reloc_export_executable()).compile_windows(
        IR.replace(b"start 4 count", b"start 5 count"))
    assert program.cache_key != changed.cache_key


def test_decoder_boundaries(program):
    plan = program.plan
    for loader in (pyreloc.load_plan, pyreloc.load_typed_plan, pyreloc.load_indexed_plan):
        with pytest.raises(pyreloc.DecodeError):
            loader(plan)
    for bad in (plan[:10], plan[:-1], plan + b"x",
                plan[:20] + struct.pack("<I", 2) + plan[24:],
                plan[:24] + struct.pack("<q", 2**63 - 1) + plan[32:],
                plan[:32] + struct.pack("<I", 0xffffffff) + plan[36:]):
        manifest = dict(program.manifest, plan_sha256=hashlib.sha256(bad).hexdigest())
        with pytest.raises((pyreloc.DecodeError, pyreloc.BindError)):
            admit_windows(IR, bad, manifest)


def test_no_partial_export():
    marked = IR.replace(b"count 2 step 1", b"count 2 step 1 {reloc.fallback}")
    with pytest.raises(UnsupportedRecipe, match="window_chain"):
        CompilerClient(reloc_export_executable()).compile_windows(marked)


@pytest.mark.parametrize("dtype", ["f16", "f32"])
def test_nested_windows_and_reversed_result_order(dtype):
    # One input, multiple windows with independent start/step pairs.
    source = np.arange(11 * 6, dtype="e" if dtype == "f16" else "f").reshape(11, 6)

    def tensor(shape):
        return f"!sym.tensor<{list(shape)}, {dtype}>"

    chains, expected, names = [], [], []
    for start in range(2):
        for step in (1, 2, 3):
            i = len(chains)
            rows = source[start::step]
            result = rows.T[1::2]
            chains.append(f"""
              %a{i} = reloc.window %x axis 0 start {start} count {len(rows)} step {step} : {tensor(source.shape)} -> {tensor(rows.shape)}
              %b{i} = reloc.transpose %a{i} perm [1, 0] : {tensor(rows.shape)} -> {tensor(rows.T.shape)}
              %c{i} = reloc.window %b{i} axis 0 start 1 count {len(result)} step 2 : {tensor(rows.T.shape)} -> {tensor(result.shape)}
            """)
            names.insert(0, f"%c{i}")
            expected.insert(0, result)
    types = ", ".join(tensor(r.shape) for r in expected)
    ir = (f"func.func @nested(%x: {tensor(source.shape)}) -> ({types}) {{"
          + "".join(chains) + f"return {', '.join(names)} : {types} }}")
    artifact = CompilerClient(reloc_export_executable()).compile_windows(ir.encode())
    outputs = [np.empty(r.shape, r.dtype) for r in expected]
    artifact.execute([source], outputs)
    for got, want in zip(outputs, expected):
        np.testing.assert_array_equal(got, want)


def test_cast_window_and_contract():
    ir = b"""func.func @f(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[3], f16> attributes {
        reloc.contract = #reloc.contract<inputs = [#reloc.tensor_desc<[8], f32>],
          outputs = [#reloc.tensor_desc<[3], f16>], guards = []>} {
        %0 = reloc.window %x axis 0 start 3 count 3 step 2 : !sym.tensor<[8], f32> -> !sym.tensor<[3], f32>
        %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<[3], f32> -> !sym.tensor<[3], f16>
        return %1 : !sym.tensor<[3], f16>
    }"""
    client = CompilerClient(reloc_export_executable())
    source = np.arange(8, dtype="f") / 7
    dest = np.empty(3, dtype="e")
    client.compile_windows(ir).execute([source], [dest])
    np.testing.assert_array_equal(dest, source[3::2].astype("e"))
    with pytest.raises(UnsupportedRecipe, match="binding_contract"):
        client.compile_windows(ir.replace(b"tensor_desc<[8], f32>",
                                          b"tensor_desc<[8], f32, offset = 1>"))
