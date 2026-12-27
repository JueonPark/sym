// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @shared_indices
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "ieee_rne" take_along_dim 1
// CHECK-NEXT: return
func.func @shared_indices(%x: !sym.tensor<["N", 5], f32>, %i: !sym.tensor<[1, 7], i64>) -> !sym.tensor<["N", 7], f16> {
  %0 = reloc.take_along_dim %x, %i axis 1 : !sym.tensor<["N", 5], f32>, !sym.tensor<[1, 7], i64> -> !sym.tensor<["N", 7], f32>
  %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<["N", 7], f32> -> !sym.tensor<["N", 7], f16>
  return %1 : !sym.tensor<["N", 7], f16>
}

// CHECK-LABEL: func.func @shared_source
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "exact" take_along_dim 0
func.func @shared_source(%x: !sym.tensor<[5, 1], f32>, %i: !sym.tensor<[2, 7], i64>) -> !sym.tensor<[2, 7], f32> {
  %0 = reloc.take_along_dim %x, %i axis 0 : !sym.tensor<[5, 1], f32>, !sym.tensor<[2, 7], i64> -> !sym.tensor<[2, 7], f32>
  return %0 : !sym.tensor<[2, 7], f32>
}

// CHECK-LABEL: func.func @retain_chain
// CHECK: reloc.take_along_dim
// CHECK-SAME: reloc.fallback
// CHECK: reloc.reshape
// CHECK-SAME: reloc.fallback
func.func @retain_chain(%x: !sym.tensor<[4, 5], f32>, %i: !sym.tensor<[1, 3], i64>) -> !sym.tensor<[12], f32> {
  %0 = reloc.take_along_dim %x, %i axis 1 : !sym.tensor<[4, 5], f32>, !sym.tensor<[1, 3], i64> -> !sym.tensor<[4, 3], f32>
  %1 = reloc.reshape %0 to [12] : !sym.tensor<[4, 3], f32> -> !sym.tensor<[12], f32>
  return %1 : !sym.tensor<[12], f32>
}
