// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @weight
// CHECK: reloc.async_h2d_plan %arg0 pinned current_stream retain_until_complete bytes 42
// CHECK-NEXT: return
func.func @weight(%x: !sym.tensor<[3, 7], f16>) -> !sym.tensor<[3, 7], f16> {
  %0 = reloc.async_h2d %x : !sym.tensor<[3, 7], f16> -> !sym.tensor<[3, 7], f16>
  return %0 : !sym.tensor<[3, 7], f16>
}

// CHECK-LABEL: func.func @host_transform
// CHECK-NOT: reloc.async_h2d_plan
// CHECK: reloc.async_h2d {{.*}}reloc.fallback_reason = "async_h2d_chain"
func.func @host_transform(%x: !sym.tensor<[3, 7], f32>) -> !sym.tensor<[7, 3], f32> {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[3, 7], f32> -> !sym.tensor<[7, 3], f32>
  %1 = reloc.async_h2d %0 : !sym.tensor<[7, 3], f32> -> !sym.tensor<[7, 3], f32>
  return %1 : !sym.tensor<[7, 3], f32>
}
