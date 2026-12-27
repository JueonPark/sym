// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @cast(%x: !sym.tensor<[3], f32>) -> !sym.tensor<[3], f16> {
  // expected-error@+1 {{expected an identical static FP16, BF16, FP32 or i8 tensor}}
  %0 = reloc.async_h2d %x : !sym.tensor<[3], f32> -> !sym.tensor<[3], f16>
  return %0 : !sym.tensor<[3], f16>
}

// -----

func.func @wrong_bytes(%x: !sym.tensor<[3], f16>) -> !sym.tensor<[3], f16> {
  // expected-error@+1 {{incorrect upload byte count}}
  %0 = reloc.async_h2d_plan %x pinned current_stream retain_until_complete bytes 12 : !sym.tensor<[3], f16> -> !sym.tensor<[3], f16>
  return %0 : !sym.tensor<[3], f16>
}
