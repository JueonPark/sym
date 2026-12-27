// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @overlap(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{copy rectangles overlap}}
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 2, 1, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// -----

func.func @out_of_bounds(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{copy rectangle outside destination}}
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 3, 3, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// -----

func.func @negative(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{copy rectangle outside destination}}
  %r = reloc.copy_regions %dst, %a, %b origins [-1, 1, 2, 3, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// -----

func.func @planes(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{copy rectangle outside destination}}
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 2, 4, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// -----

func.func @missing(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{expected a static initial tensor and one origin per copy}}
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 2] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f32>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}

// -----

func.func @cast(%dst: !sym.tensor<[2, 3, 6, 7], f32>, %a: !sym.tensor<[3, 4, 5], f32>, %b: !sym.tensor<[3, 5, 4], f16>) -> !sym.tensor<[2, 3, 6, 7], f32> {
  // expected-error @below {{incompatible copy rank or element type}}
  %r = reloc.copy_regions %dst, %a, %b origins [0, 1, 2, 3, 0, 0] : (!sym.tensor<[2, 3, 6, 7], f32>, !sym.tensor<[3, 4, 5], f32>, !sym.tensor<[3, 5, 4], f16>) -> !sym.tensor<[2, 3, 6, 7], f32>
  return %r : !sym.tensor<[2, 3, 6, 7], f32>
}
