// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @count(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[2], f32> {
  // expected-error @below {{expected a positive interleave count and static compatible shapes}}
  %out = reloc.repeat_interleave %x count 0 axis 0 : !sym.tensor<[2], f32> -> !sym.tensor<[2], f32>
  return %out : !sym.tensor<[2], f32>
}

// -----

func.func @axis(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[4], f32> {
  // expected-error @below {{interleave axis out of range}}
  %out = reloc.repeat_interleave %x count 2 axis 1 : !sym.tensor<[2], f32> -> !sym.tensor<[4], f32>
  return %out : !sym.tensor<[4], f32>
}

// -----

func.func @shape(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[4, 3], f32> {
  // expected-error @below {{interleave result disagrees with count or axis}}
  %out = reloc.repeat_interleave %x count 2 axis 1 : !sym.tensor<[2, 3], f32> -> !sym.tensor<[4, 3], f32>
  return %out : !sym.tensor<[4, 3], f32>
}

// -----

func.func @flat(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[11], f32> {
  // expected-error @below {{interleave result disagrees with count or axis}}
  %out = reloc.repeat_interleave %x count 2 : !sym.tensor<[2, 3], f32> -> !sym.tensor<[11], f32>
  return %out : !sym.tensor<[11], f32>
}

// -----

func.func @periodic(%x: !sym.tensor<[3], f32>) -> !sym.tensor<[9], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x interleave 3 tiles [3, 3] reads [0, 1] writes [3, 1] : !sym.tensor<[3], f32> -> !sym.tensor<[9], f32>
  return %out : !sym.tensor<[9], f32>
}

// -----

func.func @overlap(%x: !sym.tensor<[3], f32>) -> !sym.tensor<[6], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x interleave 2 tiles [3, 2] reads [1, 0] writes [1, 0] : !sym.tensor<[3], f32> -> !sym.tensor<[6], f32>
  return %out : !sym.tensor<[6], f32>
}
