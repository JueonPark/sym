// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @scale(%x: !sym.tensor<[4], f32>) -> !sym.tensor<[4], f32> {
  // expected-error @+1 {{expected an integer scale in [1, 255]}}
  %0 = reloc.scale %x by 256 : !sym.tensor<[4], f32> -> !sym.tensor<[4], f32>
  return %0 : !sym.tensor<[4], f32>
}

// -----

func.func @round(%x: !sym.tensor<[4], f16>) -> !sym.tensor<[4], f16> {
  // expected-error @+1 {{incorrect byte conversion stage types}}
  %0 = reloc.round_even %x : !sym.tensor<[4], f16> -> !sym.tensor<[4], f16>
  return %0 : !sym.tensor<[4], f16>
}

// -----

func.func @cuts(%x: !sym.tensor<[4], f16>) -> !sym.tensor<[4], i8> {
  // expected-error @+1 {{invalid scale or transfer cuts}}
  %0 = reloc.d2h_plan %x widen_f32 clamp_unit scale 127 round_even to_uint8 original 0 cuts [0, 1, 2, 3, 4, 6] : !sym.tensor<[4], f16> -> !sym.tensor<[4], i8>
  return %0 : !sym.tensor<[4], i8>
}

// -----

func.func @overflow(%x: !sym.tensor<[2305843009213693952], f16>) -> !sym.tensor<[2305843009213693952], i8> {
  // expected-error @+1 {{FP32 intermediate byte count overflows i64}}
  %0 = reloc.d2h_plan %x widen_f32 clamp_unit scale 127 round_even to_uint8 original 0 cuts [0, 1, 2, 3, 4, 5] : !sym.tensor<[2305843009213693952], f16> -> !sym.tensor<[2305843009213693952], i8>
  return %0 : !sym.tensor<[2305843009213693952], i8>
}
