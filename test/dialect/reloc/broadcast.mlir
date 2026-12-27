// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @torch_relocation
// CHECK: %[[BACK:.*]] = reloc.plan_result %arg0
// CHECK-SAME: perm = [0, 1, 2]
// CHECK-NEXT: reloc.broadcast_copy %[[BACK]] reads [0, 3, 0, 1] writes [24, 12, 3, 1]
// CHECK-NEXT: return
func.func @torch_relocation(%x: !sym.tensor<[2, 1, 3], f32>) -> !sym.tensor<[5, 2, 4, 3], f32> {
  %out = reloc.broadcast %x : !sym.tensor<[2, 1, 3], f32> -> !sym.tensor<[5, 2, 4, 3], f32>
  return %out : !sym.tensor<[5, 2, 4, 3], f32>
}

// CHECK-LABEL: func.func @unsupported
// CHECK-NOT: reloc.plan_result
// CHECK: reloc.broadcast %arg0
// CHECK-SAME: reloc.fallback_reason = "broadcast_input"
func.func @unsupported(%x: !sym.tensor<[1, 3], f32>) -> !sym.tensor<[2, 3], f32> {
  %out = reloc.broadcast %x {reloc.fallback} : !sym.tensor<[1, 3], f32> -> !sym.tensor<[2, 3], f32>
  return %out : !sym.tensor<[2, 3], f32>
}
