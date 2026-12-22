// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @project
// CHECK-NOT: reloc.split
// CHECK: reloc.window_plan_result %arg0 base 6
// CHECK-SAME: extent = 2, src_stride = 7, dst_stride = 1
// CHECK: reloc.window_plan_result %arg0 base 0
// CHECK-SAME: extent = 2, src_stride = 7, dst_stride = 3
// CHECK: reloc.window_plan_result %arg0 base 6
func.func @project(%x: !sym.tensor<[2, 7], f32>) -> (!sym.tensor<[2, 1], f32>, !sym.tensor<[2, 3], f32>, !sym.tensor<[2, 1], f32>) {
  %parts:3 = reloc.split %x axis 1 sizes [3, 0, 3, 1] pieces [3, 0, 3] : (!sym.tensor<[2, 7], f32>) -> (!sym.tensor<[2, 1], f32>, !sym.tensor<[2, 3], f32>, !sym.tensor<[2, 1], f32>)
  return %parts#0, %parts#1, %parts#2 : !sym.tensor<[2, 1], f32>, !sym.tensor<[2, 3], f32>, !sym.tensor<[2, 1], f32>
}
