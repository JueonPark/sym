"""Compare every read offset in a folded map with direct nested indexing."""
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def cases():
    for rows, cols in ((3, 4), (5, 7), (11, 6)):
        for row, step, col, skip in itertools.product(range(2), range(1, 4), range(2), range(1, 4)):
            xs, ys = range(row, rows, step), range(col, cols, skip)
            m, n = len(xs), len(ys)
            ir = f"""(%x: !sym.tensor<[{rows}, {cols}], f32>) -> !sym.tensor<[{n}, {m}], f32> {{
              %0 = reloc.window %x axis 0 start {row} count {m} step {step} : !sym.tensor<[{rows}, {cols}], f32> -> !sym.tensor<[{m}, {cols}], f32>
              %1 = reloc.transpose %0 perm [1, 0] : !sym.tensor<[{m}, {cols}], f32> -> !sym.tensor<[{cols}, {m}], f32>
              %2 = reloc.window %1 axis 0 start {col} count {n} step {skip} : !sym.tensor<[{cols}, {m}], f32> -> !sym.tensor<[{n}, {m}], f32>
              return %2 : !sym.tensor<[{n}, {m}], f32>
            }}
            """
            yield ir, [x * cols + y for y in ys for x in xs]


def check(opt, sources, expected):
    result = subprocess.run(['sym-opt', opt], input=sources, check=True, text=True, capture_output=True)
    plans = [line for line in result.stdout.splitlines() if 'reloc.window_plan_result' in line]
    assert len(plans) == len(expected), result.stdout
    for plan, oracle in zip(plans, expected):
        base = int(re.search(r'base (\d+)', plan)[1])
        axes = [tuple(map(int, axis)) for axis in re.findall(
            r'extent = (\d+), src_stride = (\d+), dst_stride = (\d+)', plan)]
        actual = [None] * len(oracle)
        for coords in itertools.product(*(range(extent) for extent, _, _ in axes)):
            dst = sum(i * axis[2] for i, axis in zip(coords, axes))
            assert actual[dst] is None
            actual[dst] = base + sum(i * axis[1] for i, axis in zip(coords, axes))
        assert actual == oracle, (plan, actual, oracle)


programs, expected = zip(*cases())
sources = ''.join(f'func.func @case{i}{program}' for i, program in enumerate(programs))
for flag in ('--reloc-fold', '--reloc-fold=canonicalize=false'):
    check(flag, sources, expected)

# Legacy exporters cannot silently drop the displacement.
with tempfile.TemporaryDirectory() as tmp:
    ir, plan, manifest = (Path(tmp) / p for p in ('input.mlir', 'plan.bin', 'manifest.json'))
    ir.write_text('func.func @test' + programs[-1])
    run = subprocess.run([sys.argv[1], ir, '--output', plan, '--manifest', manifest],
                         text=True, capture_output=True)
    assert run.returncode == 2, run.stderr
    assert json.loads(manifest.read_text())['reason'] == 'window_unsupported'
    assert not plan.exists()

    # The opt-in exporter must encode the displacement of the same IR.
    manifest.unlink()
    subprocess.run([sys.argv[1], ir, '--output', plan, '--manifest', manifest,
                    '--windows'], check=True)
    meta = json.loads(manifest.read_text())
    assert plan.read_bytes()[:12] == b'RPLN\x03' + bytes(7)
    assert (meta['schema_version'], meta['wire_version']) == (4, 3)
    assert meta['results'] == [dict(input=0, base=expected[-1][0], typed=False,
                                    dtype='float32', shape=[2, 4])]
