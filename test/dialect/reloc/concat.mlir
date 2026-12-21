// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sed 's/offsets \[0, 48\]/offsets [0, 44]/' | not sym-opt 2>&1 | FileCheck %s --check-prefix=OVERLAP
// OVERLAP: concat byte offsets must partition each row in order

// Each of the two outer rows has 128 bytes. A writes [0,48), B writes [48,128).
// CHECK-LABEL: func.func @inner
// CHECK: reloc.window_plan_result %arg0 base 0
// CHECK: reloc.window_plan_result %arg1 base 0
// CHECK: reloc.concat_plan %{{.*}}, %{{.*}} axis 1 offsets [0, 48]
// CHECK-SAME: -> !sym.tensor<[2, 8, 4], f32>
func.func @inner(%a: !sym.tensor<[2, 3, 4], f32>, %b: !sym.tensor<[2, 5, 4], f32>) -> !sym.tensor<[2, 8, 4], f32> {
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 3, 4], f32>, !sym.tensor<[2, 5, 4], f32>) -> !sym.tensor<[2, 8, 4], f32>
  return %r : !sym.tensor<[2, 8, 4], f32>
}

// CHECK-LABEL: func.func @producer
// CHECK-NOT: reloc.concat_plan
// CHECK: reloc.concat {{.*}}reloc.fallback
func.func @producer(%a: !sym.tensor<[2], f32>, %b: !sym.tensor<[1], f32>) -> !sym.tensor<[4], f32> {
  %x = reloc.pad %a axis 0 lo 0 hi 1 value (0.0 : f32) : !sym.tensor<[2], f32> -> !sym.tensor<[3], f32>
  %r = reloc.concat %x, %b axis 0 : (!sym.tensor<[3], f32>, !sym.tensor<[1], f32>) -> !sym.tensor<[4], f32>
  return %r : !sym.tensor<[4], f32>
}
