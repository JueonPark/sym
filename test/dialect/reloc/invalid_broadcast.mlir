// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @incompatible(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[4, 3], f32> {
  // expected-error @below {{only singleton dimensions may expand}}
  %out = reloc.broadcast %x : !sym.tensor<[2, 3], f32> -> !sym.tensor<[4, 3], f32>
  return %out : !sym.tensor<[4, 3], f32>
}

// -----

func.func @overlap(%x: !sym.tensor<[1, 3], f32>) -> !sym.tensor<[4, 3], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x reads [0, 1] writes [0, 1] : !sym.tensor<[1, 3], f32> -> !sym.tensor<[4, 3], f32>
  return %out : !sym.tensor<[4, 3], f32>
}

// -----

func.func @bounds(%x: !sym.tensor<[1, 3], f32>) -> !sym.tensor<[4, 3], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x reads [3, 1] writes [3, 1] : !sym.tensor<[1, 3], f32> -> !sym.tensor<[4, 3], f32>
  return %out : !sym.tensor<[4, 3], f32>
}
