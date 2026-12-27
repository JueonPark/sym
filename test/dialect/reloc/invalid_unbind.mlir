// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @order(%x: !sym.tensor<[1, 3], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{expected a permutation of backing axes}}
  %v = reloc.unbind %x order [0, 0] axis 0 : (!sym.tensor<[1, 3], f32>) -> !sym.tensor<[3], f32>
  return %v : !sym.tensor<[3], f32>
}

// -----

func.func @arity(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{expected one view per unbound coordinate}}
  %v = reloc.unbind %x order [0, 1] axis 0 : (!sym.tensor<[2, 3], f32>) -> !sym.tensor<[3], f32>
  return %v : !sym.tensor<[3], f32>
}

// -----

func.func @rank(%x: !sym.tensor<[1, 3], f32>) -> !sym.tensor<[1, 3], f32> {
  // expected-error @below {{unbind view shape or dtype mismatch}}
  %v = reloc.unbind %x order [0, 1] axis 0 : (!sym.tensor<[1, 3], f32>) -> !sym.tensor<[1, 3], f32>
  return %v : !sym.tensor<[1, 3], f32>
}

// -----

func.func @offset(%x: !sym.tensor<[3, 1], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{unbind map disagrees with fixed coordinates}}
  %v = reloc.unbind_views %x order [0, 1] axis 1 strides [1] offsets [1] : (!sym.tensor<[3, 1], f32>) -> !sym.tensor<[3], f32>
  return %v : !sym.tensor<[3], f32>
}
