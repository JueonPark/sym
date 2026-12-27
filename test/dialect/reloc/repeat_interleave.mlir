// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @axis
// CHECK: %[[BACK:.*]] = reloc.plan_result %arg0
// CHECK-SAME: perm = [0, 1, 2]
// CHECK-NEXT: reloc.broadcast_copy %[[BACK]] interleave 4 axis 1 tiles [2, 3, 4, 5] reads [15, 5, 0, 1] writes [60, 20, 5, 1]
// CHECK-NEXT: return
func.func @axis(%x: !sym.tensor<[2, 3, 5], f32>) -> !sym.tensor<[2, 12, 5], f32> {
  %out = reloc.repeat_interleave %x count 4 axis 1 : !sym.tensor<[2, 3, 5], f32> -> !sym.tensor<[2, 12, 5], f32>
  return %out : !sym.tensor<[2, 12, 5], f32>
}

// CHECK-LABEL: func.func @flat
// CHECK: reloc.broadcast_copy %{{.*}} interleave 3 tiles [6, 3] reads [1, 0] writes [3, 1]
func.func @flat(%x: !sym.tensor<[2, 3], f16>) -> !sym.tensor<[18], f16> {
  %out = reloc.repeat_interleave %x count 3 : !sym.tensor<[2, 3], f16> -> !sym.tensor<[18], f16>
  return %out : !sym.tensor<[18], f16>
}

// CHECK-LABEL: func.func @unsupported
// CHECK-NOT: reloc.plan_result
// CHECK: reloc.repeat_interleave %arg0
// CHECK-SAME: reloc.fallback_reason = "interleave_input"
func.func @unsupported(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[4], f32> {
  %out = reloc.repeat_interleave %x count 2 {reloc.fallback} : !sym.tensor<[2], f32> -> !sym.tensor<[4], f32>
  return %out : !sym.tensor<[4], f32>
}
