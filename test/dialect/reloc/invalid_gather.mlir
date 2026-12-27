// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @axis(%x: !sym.tensor<[3, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[2, 3], f32> {
  // expected-error @below {{gather requires matrices, i32/i64 indices and axis 0 or 1}}
  %v = reloc.gather %x, %i axis 2 : !sym.tensor<[3, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[2, 3], f32>
  return %v : !sym.tensor<[2, 3], f32>
}

// -----

func.func @broadcast(%x: !sym.tensor<[1, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[2, 3], f32> {
  // expected-error @below {{gather exceeds the non-selected source dimension}}
  %v = reloc.gather %x, %i axis 1 : !sym.tensor<[1, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[2, 3], f32>
  return %v : !sym.tensor<[2, 3], f32>
}

// -----

func.func @result(%x: !sym.tensor<[3, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[2, 4], f32> {
  // expected-error @below {{gather result must have the index shape}}
  %v = reloc.gather %x, %i axis 0 : !sym.tensor<[3, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[2, 4], f32>
  return %v : !sym.tensor<[2, 4], f32>
}
