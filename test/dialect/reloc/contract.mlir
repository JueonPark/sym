// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @multi
// CHECK-SAME: #reloc.tensor_desc<[N, 4], f32, strides = [K, 1], offset = 2>
// CHECK-SAME: #reloc.guard<le, 4, K>
// CHECK: reloc.transpose
// CHECK-SAME: reloc.fallback_reason = "binding_contract"
// CHECK-NOT: reloc.plan_result
func.func @multi(%x: !sym.tensor<[N, 4], f32>, %i: !sym.tensor<[K], i64>)
    -> (!sym.tensor<[K], i64>, !sym.tensor<[4, N], f32>) attributes {
  reloc.contract = #reloc.contract<
    inputs = [#reloc.tensor_desc<[N, 4], f32, strides = [K, 1], offset = 2>,
              #reloc.tensor_desc<[K], i64>],
    outputs = [#reloc.tensor_desc<[K], i64>, #reloc.tensor_desc<[4, N], f32>],
    guards = [#reloc.guard<le, 4, K>, #reloc.guard<eq, N mod 2, 0>]>} {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[N, 4], f32> -> !sym.tensor<[4, N], f32>
  return %i, %0 : !sym.tensor<[K], i64>, !sym.tensor<[4, N], f32>
}

// CHECK-LABEL: func.func @broadcast
// CHECK-SAME: strides = [0, 1]
// CHECK: reloc.fallback_reason = "binding_contract"
func.func @broadcast(%x: !sym.tensor<[N, 4], f32>) -> !sym.tensor<[4, N], f32> attributes {
  reloc.contract = #reloc.contract<
    inputs = [#reloc.tensor_desc<[N, 4], f32, strides = [0, 1]>],
    outputs = [#reloc.tensor_desc<[4, N], f32>], guards = []>} {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[N, 4], f32> -> !sym.tensor<[4, N], f32>
  return %0 : !sym.tensor<[4, N], f32>
}

// CHECK-LABEL: func.func @dense
// CHECK-SAME: reloc.contract
// CHECK: reloc.plan_result
func.func @dense(%x: !sym.tensor<[N, 4], f32>) -> !sym.tensor<[4, N], f32> attributes {
  reloc.contract = #reloc.contract<
    inputs = [#reloc.tensor_desc<[N, 4], f32>],
    outputs = [#reloc.tensor_desc<[4, N], f32>], guards = []>} {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[N, 4], f32> -> !sym.tensor<[4, N], f32>
  return %0 : !sym.tensor<[4, N], f32>
}
