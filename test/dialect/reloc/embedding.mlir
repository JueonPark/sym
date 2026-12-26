// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @tokens
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "ieee_rne" embedding 0
// CHECK-NEXT: return
func.func @tokens(%w: !sym.tensor<[32, 8], f32>, %i: !sym.tensor<["B", "T"], i64>) -> !sym.tensor<["B", "T", 8], f16> {
  %0 = reloc.embedding %w, %i axis 0 : !sym.tensor<[32, 8], f32>, !sym.tensor<["B", "T"], i64> -> !sym.tensor<["B", "T", 8], f32>
  %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<["B", "T", 8], f32> -> !sym.tensor<["B", "T", 8], f16>
  return %1 : !sym.tensor<["B", "T", 8], f16>
}

// CHECK-LABEL: func.func @vector
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "exact" embedding 0
func.func @vector(%w: !sym.tensor<[8, 4], f16>, %i: !sym.tensor<[5], i32>) -> !sym.tensor<[5, 4], f16> {
  %0 = reloc.embedding %w, %i axis 0 : !sym.tensor<[8, 4], f16>, !sym.tensor<[5], i32> -> !sym.tensor<[5, 4], f16>
  return %0 : !sym.tensor<[5, 4], f16>
}

// CHECK-LABEL: func.func @escaping
// CHECK: reloc.embedding
// CHECK-SAME: reloc.fallback
// CHECK: reloc.cast
// CHECK-SAME: reloc.fallback_reason = "structural"
func.func @escaping(%w: !sym.tensor<[8, 4], f32>, %i: !sym.tensor<[5], i32>) -> (!sym.tensor<[5, 4], f32>, !sym.tensor<[5, 4], f16>) {
  %0 = reloc.embedding %w, %i axis 0 : !sym.tensor<[8, 4], f32>, !sym.tensor<[5], i32> -> !sym.tensor<[5, 4], f32>
  %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<[5, 4], f32> -> !sym.tensor<[5, 4], f16>
  return %0, %1 : !sym.tensor<[5, 4], f32>, !sym.tensor<[5, 4], f16>
}
