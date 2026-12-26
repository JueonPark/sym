// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @incompatible(%x: !sym.tensor<[3, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[2, 3], f32> {
  // expected-error @below {{cannot prove take_along_dim broadcast}}
  %v = reloc.take_along_dim %x, %i axis 1 : !sym.tensor<[3, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[2, 3], f32>
  return %v : !sym.tensor<[2, 3], f32>
}

// -----

func.func @wrong_result(%x: !sym.tensor<[3, 4], f32>, %i: !sym.tensor<[1, 3], i64>) -> !sym.tensor<[1, 3], f32> {
  // expected-error @below {{take_along_dim result must have the broadcast shape}}
  %v = reloc.take_along_dim %x, %i axis 1 : !sym.tensor<[3, 4], f32>, !sym.tensor<[1, 3], i64> -> !sym.tensor<[1, 3], f32>
  return %v : !sym.tensor<[1, 3], f32>
}

// -----

func.func @wrong_index(%x: !sym.tensor<[3, 4], f32>, %i: !sym.tensor<[2, 4], i32>) -> !sym.tensor<[2, 4], f32> {
  // expected-error @below {{take_along_dim requires matrices, i64 indices and axis 0 or 1}}
  %v = reloc.take_along_dim %x, %i axis 0 : !sym.tensor<[3, 4], f32>, !sym.tensor<[2, 4], i32> -> !sym.tensor<[2, 4], f32>
  return %v : !sym.tensor<[2, 4], f32>
}
