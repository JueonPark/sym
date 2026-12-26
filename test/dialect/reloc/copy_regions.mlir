// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sed 's/offsets \[36, 504\]/offsets [0, 504]/' | not sym-opt 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: copy byte offsets disagree with origins

// CHECK-LABEL: func.func @images
// CHECK: reloc.window_plan_result %arg0 base 0
// CHECK: reloc.window_plan_result %arg1 base 0
// CHECK: reloc.window_plan_result %arg2 base 0
// CHECK: reloc.copy_plan %{{.*}} origins [0, 1, 2, 3, 0, 0] offsets [36, 504]
func.func @images(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 2, 3, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// CHECK-LABEL: func.func @adjacent
// CHECK: reloc.copy_plan %{{.*}} offsets [0, 6]
func.func @adjacent(%dst: !sym.tensor<[4, 7], f16>, %a: !sym.tensor<[4, 3], f16>, %b: !sym.tensor<[4, 4], f16>) -> !sym.tensor<[4, 7], f16> {
  %r = reloc.copy_regions %dst, %a, %b origins [0, 0, 0, 0, 0, 3] : (!sym.tensor<[4, 7], f16>, !sym.tensor<[4, 3], f16>, !sym.tensor<[4, 4], f16>) -> !sym.tensor<[4, 7], f16>
  return %r : !sym.tensor<[4, 7], f16>
}
