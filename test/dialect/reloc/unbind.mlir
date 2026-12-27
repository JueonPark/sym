// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// The packed transfer has no physical transpose. Each layer is a view of
// the same backing and requires only its remaining strides and displacement.
// CHECK-LABEL: func.func @torch_relocation
// CHECK: %[[BACK:.*]] = reloc.plan_result %arg0
// CHECK-SAME: perm = [0, 1, 2]
// CHECK-NEXT: %{{.*}}:3 = reloc.unbind_views %[[BACK]] order [0, 2, 1] axis 0 strides [1, 2] offsets [0, 8, 16]
// CHECK-NEXT: return
func.func @torch_relocation(%x: !sym.tensor<[3, 4, 2], bf16>) -> (!sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>) {
  %parts:3 = reloc.unbind %x order [0, 2, 1] axis 0 : (!sym.tensor<[3, 4, 2], bf16>) -> (!sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>)
  return %parts#0, %parts#1, %parts#2 : !sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>, !sym.tensor<[2, 4], bf16>
}

// CHECK-LABEL: func.func @inner
// CHECK: reloc.unbind_views %{{.*}} order [0, 1, 2] axis 1 strides [6, 1] offsets [0, 3]
func.func @inner(%x: !sym.tensor<[5, 2, 3], f32>) -> (!sym.tensor<[5, 3], f32>, !sym.tensor<[5, 3], f32>) {
  %parts:2 = reloc.unbind %x order [0, 1, 2] axis 1 : (!sym.tensor<[5, 2, 3], f32>) -> (!sym.tensor<[5, 3], f32>, !sym.tensor<[5, 3], f32>)
  return %parts#0, %parts#1 : !sym.tensor<[5, 3], f32>, !sym.tensor<[5, 3], f32>
}
