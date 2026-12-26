// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @factor(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[6, 3], f32> {
  // expected-error @below {{expected positive repeat factors matching the result}}
  %out = reloc.repeat %x factors [0, 1] : !sym.tensor<[2, 3], f32> -> !sym.tensor<[6, 3], f32>
  return %out : !sym.tensor<[6, 3], f32>
}

// -----

func.func @rank(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[6, 3], f32> {
  // expected-error @below {{expected one repeat factor per result dimension}}
  %out = reloc.repeat %x factors [3] : !sym.tensor<[2, 3], f32> -> !sym.tensor<[6, 3], f32>
  return %out : !sym.tensor<[6, 3], f32>
}

// -----

func.func @overflow(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[4611686018427387904], f32> {
  // expected-error @below {{expected static positive broadcast shapes of the same dtype}}
  %out = reloc.repeat %x factors [2305843009213693952] : !sym.tensor<[2], f32> -> !sym.tensor<[4611686018427387904], f32>
  return %out : !sym.tensor<[4611686018427387904], f32>
}

// -----

func.func @period(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[6], f32> {
  // expected-error @below {{expected tile axes matching source periods}}
  %out = reloc.broadcast_copy %x tiles [2, 3] reads [0, 1] writes [3, 1] : !sym.tensor<[2], f32> -> !sym.tensor<[6], f32>
  return %out : !sym.tensor<[6], f32>
}

// -----

func.func @overlap(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[6], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x tiles [3, 2] reads [0, 1] writes [0, 1] : !sym.tensor<[2], f32> -> !sym.tensor<[6], f32>
  return %out : !sym.tensor<[6], f32>
}

// -----

func.func @fractional(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[5], f32> {
  // expected-error @below {{expected positive repeat factors matching the result}}
  %out = reloc.repeat %x factors [2] : !sym.tensor<[2], f32> -> !sym.tensor<[5], f32>
  return %out : !sym.tensor<[5], f32>
}

// -----

func.func @wrong_axis(%x: !sym.tensor<[2], f32>) -> !sym.tensor<[6], f32> {
  // expected-error @below {{expected singleton reads and non-overlapping dense writes}}
  %out = reloc.broadcast_copy %x tiles [3, 2] reads [1, 0] writes [2, 1] : !sym.tensor<[2], f32> -> !sym.tensor<[6], f32>
  return %out : !sym.tensor<[6], f32>
}
