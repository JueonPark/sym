// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @gather_cast
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "ieee_rne"
// CHECK-SAME: gather 1
// CHECK-NEXT: return
func.func @gather_cast(%x: !sym.tensor<[8, 5], f32>, %i: !sym.tensor<[3, 7], i64>) -> !sym.tensor<[3, 7], f16> {
  %0 = reloc.gather %x, %i axis 1 : !sym.tensor<[8, 5], f32>, !sym.tensor<[3, 7], i64> -> !sym.tensor<[3, 7], f32>
  %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<[3, 7], f32> -> !sym.tensor<[3, 7], f16>
  return %1 : !sym.tensor<[3, 7], f16>
}

// CHECK-LABEL: func.func @rows
// CHECK: reloc.indexed_plan_result %arg0, %arg1
// CHECK-SAME: "exact"
// CHECK-SAME: gather 0
func.func @rows(%x: !sym.tensor<[4, 5], f32>, %i: !sym.tensor<[6, 3], i32>) -> !sym.tensor<[6, 3], f32> {
  %0 = reloc.gather %x, %i axis 0 : !sym.tensor<[4, 5], f32>, !sym.tensor<[6, 3], i32> -> !sym.tensor<[6, 3], f32>
  return %0 : !sym.tensor<[6, 3], f32>
}

// CHECK-LABEL: func.func @layout_after_gather
// CHECK: reloc.gather
// CHECK-SAME: reloc.fallback
// CHECK: reloc.reshape
// CHECK-SAME: reloc.fallback
func.func @layout_after_gather(%x: !sym.tensor<[4, 5], f32>, %i: !sym.tensor<[2, 3], i32>) -> !sym.tensor<[6], f32> {
  %0 = reloc.gather %x, %i axis 1 : !sym.tensor<[4, 5], f32>, !sym.tensor<[2, 3], i32> -> !sym.tensor<[2, 3], f32>
  %1 = reloc.reshape %0 to [6] : !sym.tensor<[2, 3], f32> -> !sym.tensor<[6], f32>
  return %1 : !sym.tensor<[6], f32>
}
