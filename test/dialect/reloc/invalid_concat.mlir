// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @axis(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 8], f32> {
  // expected-error @below {{expected a normalized concat axis}}
  %r = reloc.concat %a, %b axis 2 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 8], f32>
  return %r : !sym.tensor<[2, 8], f32>
}

// -----

func.func @prefix(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[3, 5], f32>) -> !sym.tensor<[2, 8], f32> {
  // expected-error @below {{incompatible concat shape or element type}}
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[3, 5], f32>) -> !sym.tensor<[2, 8], f32>
  return %r : !sym.tensor<[2, 8], f32>
}

// -----

func.func @suffix(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[4, 3], f32> {
  // expected-error @below {{incompatible concat shape or element type}}
  %r = reloc.concat %a, %b axis 0 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[2, 5], f32>) -> !sym.tensor<[4, 3], f32>
  return %r : !sym.tensor<[4, 3], f32>
}

// -----

func.func @dtype(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[2, 5], f16>) -> !sym.tensor<[2, 8], f32> {
  // expected-error @below {{incompatible concat shape or element type}}
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[2, 5], f16>) -> !sym.tensor<[2, 8], f32>
  return %r : !sym.tensor<[2, 8], f32>
}

// -----

func.func @overflow(%a: !sym.tensor<[1], f32>, %b: !sym.tensor<[1], f32>) -> !sym.tensor<[2305843009213693952], f32> {
  // expected-error @below {{expected bounded static concat}}
  %r = reloc.concat %a, %b axis 0 : (!sym.tensor<[1], f32>, !sym.tensor<[1], f32>) -> !sym.tensor<[2305843009213693952], f32>
  return %r : !sym.tensor<[2305843009213693952], f32>
}

// -----

func.func @short(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 7], f32> {
  // expected-error @below {{concat segment exceeds the output}}
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 7], f32>
  return %r : !sym.tensor<[2, 7], f32>
}

// -----

func.func @gap(%a: !sym.tensor<[2, 3], f32>, %b: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 9], f32> {
  // expected-error @below {{concat segments must cover every row}}
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 3], f32>, !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 9], f32>
  return %r : !sym.tensor<[2, 9], f32>
}

// -----

func.func @empty(%a: !sym.tensor<[2, 0], f32>, %b: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 5], f32> {
  // expected-error @below {{incompatible concat shape or element type}}
  %r = reloc.concat %a, %b axis 1 : (!sym.tensor<[2, 0], f32>, !sym.tensor<[2, 5], f32>) -> !sym.tensor<[2, 5], f32>
  return %r : !sym.tensor<[2, 5], f32>
}
