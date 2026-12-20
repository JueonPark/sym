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

This is a compiler IR operation. The v0, v1 and v2 exporter returns
`window_unsupported` without writing a plan. It cannot represent the extra
base displacement. A consumer must retain the original FX region until a
compatible artifact can be exported, bound and executed.
