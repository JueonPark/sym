// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sed 's/offsets \[0, 36\]/offsets [0, 32]/' | not sym-opt 2>&1 | FileCheck %s --check-prefix=OVERLAP
// OVERLAP: slots must cover the batch in order without gaps or overlap

// CHECK-LABEL: func.func @images
// CHECK: reloc.window_plan_result %arg0 base 0
// CHECK-SAME: dst_axis = 0
// CHECK: reloc.window_plan_result %arg1 base 0
// CHECK-SAME: dst_axis = 1
// CHECK: reloc.stack_plan %{{.*}}, %{{.*}} offsets [0, 36]
// CHECK-SAME: -> !sym.tensor<[2, 3, 3], f32>
func.func @images(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[3, 2], f32>) -> !sym.tensor<[2, 3, 3], f32> {
  %x = reloc.pad %a axis 0 lo 0 hi 1 value (0.0 : f32) : !sym.tensor<[2, 3], f32> -> !sym.tensor<[3, 3], f32>
  %y = reloc.pad %b axis 1 lo 0 hi 1 value (0.0 : f32) : !sym.tensor<[3, 2], f32> -> !sym.tensor<[3, 3], f32>
  %r = reloc.stack %x, %y axis 0 : (!sym.tensor<[3, 3], f32>, !sym.tensor<[3, 3], f32>) -> !sym.tensor<[2, 3, 3], f32>
  return %r : !sym.tensor<[2, 3, 3], f32>
}

// CHECK-LABEL: func.func @escape
// CHECK-NOT: reloc.stack_plan
// CHECK: reloc.stack {{.*}}reloc.fallback
func.func @escape(%a: !sym.tensor<[2], f32>, %b: !sym.tensor<[3], f32>) -> (!sym.tensor<[2, 3], f32>, !sym.tensor<[3], f32>) {
  %x = reloc.pad %a axis 0 lo 0 hi 1 value (0.0 : f32) : !sym.tensor<[2], f32> -> !sym.tensor<[3], f32>
  %r = reloc.stack %x, %b axis 0 : (!sym.tensor<[3], f32>, !sym.tensor<[3], f32>) -> !sym.tensor<[2, 3], f32>
  return %r, %x : !sym.tensor<[2, 3], f32>, !sym.tensor<[3], f32>
}
