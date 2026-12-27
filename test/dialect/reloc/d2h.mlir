// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @host
// CHECK: reloc.d2h_plan %arg0 widen_f32 clamp_unit scale 255 round_even to_uint8 original 0 cuts [0, 1, 2, 3, 4, 5]
// CHECK-NEXT: return
func.func @host(%x: !sym.tensor<[2, 17], f16>) -> !sym.tensor<[2, 17], i8> {
  %0 = reloc.d2h %x : !sym.tensor<[2, 17], f16> -> !sym.tensor<[2, 17], f16>
  %1 = reloc.cast %0 policy exact : !sym.tensor<[2, 17], f16> -> !sym.tensor<[2, 17], f32>
  %2 = reloc.clamp_unit %1 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %3 = reloc.scale %2 by 255 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %4 = reloc.round_even %3 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %5 = reloc.to_uint8 %4 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], i8>
  return %5 : !sym.tensor<[2, 17], i8>
}

// CHECK-LABEL: func.func @device
// CHECK: reloc.d2h_plan %arg0 widen_f32 clamp_unit scale 127 round_even to_uint8 original 5 cuts [0, 1, 2, 3, 4, 5]
// CHECK-NEXT: return
func.func @device(%x: !sym.tensor<[2, 17], f16>) -> !sym.tensor<[2, 17], i8> {
  %0 = reloc.cast %x policy exact : !sym.tensor<[2, 17], f16> -> !sym.tensor<[2, 17], f32>
  %1 = reloc.clamp_unit %0 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %2 = reloc.scale %1 by 127 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %3 = reloc.round_even %2 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %4 = reloc.to_uint8 %3 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], i8>
  %5 = reloc.d2h %4 : !sym.tensor<[2, 17], i8> -> !sym.tensor<[2, 17], i8>
  return %5 : !sym.tensor<[2, 17], i8>
}

// CHECK-LABEL: func.func @wrong_order
// CHECK: reloc.d2h
// CHECK-SAME: reloc.fallback_reason = "d2h_chain"
// CHECK-NOT: reloc.d2h_plan
func.func @wrong_order(%x: !sym.tensor<[2, 17], f16>) -> !sym.tensor<[2, 17], i8> {
  %0 = reloc.d2h %x : !sym.tensor<[2, 17], f16> -> !sym.tensor<[2, 17], f16>
  %1 = reloc.cast %0 policy exact : !sym.tensor<[2, 17], f16> -> !sym.tensor<[2, 17], f32>
  %2 = reloc.scale %1 by 127 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %3 = reloc.clamp_unit %2 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %4 = reloc.round_even %3 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], f32>
  %5 = reloc.to_uint8 %4 : !sym.tensor<[2, 17], f32> -> !sym.tensor<[2, 17], i8>
  return %5 : !sym.tensor<[2, 17], i8>
}
