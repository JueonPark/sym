# Static window folding

A `reloc.window` selects a positive number of elements from one axis.
The caller normalizes the start, count and step according to the source
operation. Slicing may clip an endpoint, while an out-of-range narrow
must retain the original error. The IR requires all selected indices to
lie inside the input.

```mlir
func.func @sample(%x: !sym.tensor<[11, 6], f32>) -> !sym.tensor<[6, 4], f32> {
  %0 = reloc.window %x axis 0 start 1 count 4 step 2 : !sym.tensor<[11, 6], f32> -> !sym.tensor<[4, 6], f32>
  %1 = reloc.transpose %0 perm [1, 0] : !sym.tensor<[4, 6], f32> -> !sym.tensor<[6, 4], f32>
  return %1 : !sym.tensor<[6, 4], f32>
}
```

For `x[1:-2:2].transpose(0, 1)`, output `[i, j]` reads `x[1 + 2*j, i]`.
The folded `reloc.window_plan_result` retains the input shape `[11, 6]`
and records base 6 and source strides `[1, 12]`. Its largest read index
is 47, inside the 66-element allocation. A second window adds its start
times the **current** source stride to the base and scales that stride by
its step. Canonicalization can merge contiguous axes and keeps the
materialization requirement.

## Ordered stages and safety

Base and strides count source elements. Subtract leading pad widths before
calculating a valid read. Padding cells use the fill recorded at its entry
stage. Channel parameters consumed before a window follow the composed
coordinates. Later casts keep their policies and order, including lossy
round trips.

The folder checks signed 64-bit arithmetic and keeps the original chain if
a size or bound is unknown, a window crosses a fill boundary or distinct
fills disagree at a corner. The result verifier checks every maximum
source address and requires disjoint, dense destination writes. The tests
in [window.mlir](../test/dialect/reloc/window.mlir) run with and without
canonicalization and compare the resulting maps against nested indexing.

## Execution boundary

Use `sym-reloc-export --windows` for wire v3. Add `--typed` for ordered
casts. Without `--windows`, the exporter still returns `window_unsupported`
and writes no plan. Each chain must contain a window and may also use
transpose, reshape, pad and supported FP16/FP32 casts. The inputs must be
live, dense, static FP16/FP32 tensors of rank 1 through 64. Intermediate
results cannot escape or have multiple users. Each chain must fold fully.

Save the example above as `sample.mlir`. With the built Python bindings
on `PYTHONPATH` and `SYM_RELOC_EXPORT` pointing to the exporter, run

```python
from pathlib import Path
import numpy as np
from reloc_torch.compiler import CompilerClient

client = CompilerClient.from_environment()
artifact = client.compile_windows(Path("sample.mlir").read_bytes())
x = np.arange(66, dtype=np.float32).reshape(11, 6)
out = np.empty((6, 4), dtype=np.float32)
artifact.execute([x], [out])
np.testing.assert_array_equal(out, x[1:-2:2].T)
```

Execution is synchronous on the host. Pass C-contiguous, naturally aligned
native float buffers in argument and return order. Results must be writable
and disjoint from every input and one another. The program checks all
buffers before it writes. It never saves pointers between calls.
`compile_windows` uses a separate 16-entry in-memory cache per client,
keyed by MLIR bytes and exporter content identity including canonicalization.
Reload a saved pair with `reloc_torch.window_artifact.admit_windows(mlir,
plan, manifest)` using the original MLIR bytes, plan bytes and parsed JSON.
This API does not rewrite FX, create views, offload work to CUDA or handle
dynamic sizes and explicit binding guards.
