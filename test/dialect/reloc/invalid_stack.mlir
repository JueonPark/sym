// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @shape(%a: !sym.tensor<[2], f32>, %b: !sym.tensor<[3], f32>) -> !sym.tensor<[2, 3], f32> {
  // expected-error @below {{slot shape or dtype differs from the batch}}
  %r = reloc.stack %a, %b axis 0 : (!sym.tensor<[2], f32>, !sym.tensor<[3], f32>) -> !sym.tensor<[2, 3], f32>
  return %r : !sym.tensor<[2, 3], f32>
}

// -----

func.func @dtype(%a: !sym.tensor<[3], f16>, %b: !sym.tensor<[3], f32>) -> !sym.tensor<[2, 3], f32> {
  // expected-error @below {{slot shape or dtype differs from the batch}}
  %r = reloc.stack %a, %b axis 0 : (!sym.tensor<[3], f16>, !sym.tensor<[3], f32>) -> !sym.tensor<[2, 3], f32>
  return %r : !sym.tensor<[2, 3], f32>
}

// -----

func.func @axis(%a: !sym.tensor<[3], f32>, %b: !sym.tensor<[3], f32>) -> !sym.tensor<[3, 2], f32> {
  // expected-error @below {{requires normalized leading axis}}
  %r = reloc.stack %a, %b axis 1 : (!sym.tensor<[3], f32>, !sym.tensor<[3], f32>) -> !sym.tensor<[3, 2], f32>
  return %r : !sym.tensor<[3, 2], f32>
}

// -----

func.func @overflow(%a: !sym.tensor<[2000000000000000000], f32>) -> !sym.tensor<[2, 2000000000000000000], f32> {
  // expected-error @below {{expected bounded batch with one slot per input}}
  %r = reloc.stack %a, %a axis 0 : (!sym.tensor<[2000000000000000000], f32>, !sym.tensor<[2000000000000000000], f32>) -> !sym.tensor<[2, 2000000000000000000], f32>
  return %r : !sym.tensor<[2, 2000000000000000000], f32>
}
