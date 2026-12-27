// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// Source [2, 3] is padded to [1, 2, 3]. Each i maps to i % n.
// CHECK-LABEL: func.func @tile
// CHECK: %[[BACK:.*]] = reloc.plan_result %arg0
// CHECK-SAME: perm = [0, 1]
// CHECK-NEXT: reloc.broadcast_copy %[[BACK]] tiles [5, 4, 2, 2, 3] reads [0, 0, 3, 0, 1] writes [48, 12, 6, 3, 1]
// CHECK-NEXT: return
func.func @tile(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[5, 8, 6], f32> {
  %out = reloc.repeat %x factors [5, 4, 2] : !sym.tensor<[2, 3], f32> -> !sym.tensor<[5, 8, 6], f32>
  return %out : !sym.tensor<[5, 8, 6], f32>
}

// CHECK-LABEL: func.func @ones
// CHECK: reloc.broadcast_copy %{{.*}} tiles [2, 3] reads [3, 1] writes [3, 1]
func.func @ones(%x: !sym.tensor<[2, 3], f16>) -> !sym.tensor<[2, 3], f16> {
  %out = reloc.repeat %x factors [1, 1] : !sym.tensor<[2, 3], f16> -> !sym.tensor<[2, 3], f16>
  return %out : !sym.tensor<[2, 3], f16>
}

// CHECK-LABEL: func.func @unsupported
// CHECK-NOT: reloc.plan_result
// CHECK: reloc.repeat %arg0
// CHECK-SAME: reloc.fallback_reason = "repeat_input"
func.func @unsupported(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[4], f32> {
  %out = reloc.repeat %x factors [2] {reloc.fallback} : !sym.tensor<[2], f32> -> !sym.tensor<[4], f32>
  return %out : !sym.tensor<[4], f32>
}
