// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @column
// CHECK: reloc.masked_fill_plan %arg0, %arg1 host_mask [0, 1, 0] bits 4286578688
// CHECK-NEXT: return
func.func @column(%x: !sym.tensor<[2, 3, 5], f32>, %m: !sym.tensor<[3, 1], i1>) -> !sym.tensor<[2, 3, 5], f32> {
  %0 = reloc.masked_fill %x, %m bits 4286578688 : !sym.tensor<[2, 3, 5], f32>, !sym.tensor<[3, 1], i1> -> !sym.tensor<[2, 3, 5], f32>
  return %0 : !sym.tensor<[2, 3, 5], f32>
}

// CHECK-LABEL: func.func @row
// CHECK: reloc.masked_fill_plan %arg0, %arg1 host_mask [0, 1] bits 32768
func.func @row(%x: !sym.tensor<[3, 5], f16>, %m: !sym.tensor<[5], i1>) -> !sym.tensor<[3, 5], f16> {
  %0 = reloc.masked_fill %x, %m bits 32768 : !sym.tensor<[3, 5], f16>, !sym.tensor<[5], i1> -> !sym.tensor<[3, 5], f16>
  return %0 : !sym.tensor<[3, 5], f16>
}

// CHECK-LABEL: func.func @unsupported
// CHECK: reloc.masked_fill
// CHECK-SAME: reloc.fallback_reason = "masked_fill_chain"
// CHECK: reloc.cast
// CHECK-SAME: reloc.fallback
func.func @unsupported(%x: !sym.tensor<[3, 5], f32>, %m: !sym.tensor<[5], i1>) -> !sym.tensor<[3, 5], f16> {
  %0 = reloc.masked_fill %x, %m bits 0 : !sym.tensor<[3, 5], f32>, !sym.tensor<[5], i1> -> !sym.tensor<[3, 5], f32>
  %1 = reloc.cast %0 policy ieee_rne : !sym.tensor<[3, 5], f32> -> !sym.tensor<[3, 5], f16>
  return %1 : !sym.tensor<[3, 5], f16>
}
