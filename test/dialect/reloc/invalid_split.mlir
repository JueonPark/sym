// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{split sizes must cover the axis}}
  %part = reloc.split %x axis 0 sizes [3, 3] pieces [0] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{split size outside remaining extent}}
  %part = reloc.split %x axis 0 sizes [3, 5] pieces [0] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{split size outside remaining extent}}
  %part = reloc.split %x axis 0 sizes [3, -1, 5] pieces [0] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{expected a valid nonempty split piece}}
  %part = reloc.split %x axis 0 sizes [3, 0, 4] pieces [1] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{expected a valid nonempty split piece}}
  %part = reloc.split %x axis 0 sizes [3, 4] pieces [2] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

func.func @invalid(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{split result shape mismatch}}
  %part = reloc.split %x axis 0 sizes [3, 4] pieces [1] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[3], f32>)
  return %part : !sym.tensor<[3], f32>
}

// -----

// A requested chunk count cannot justify a fifth result in this partition.
func.func @missing_chunk(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[1], f32> {
  // expected-error @below {{expected a valid nonempty split piece}}
  %part = reloc.split %x axis 0 sizes [2, 2, 2, 1] pieces [4] : (!sym.tensor<[7], f32>) -> (!sym.tensor<[1], f32>)
  return %part : !sym.tensor<[1], f32>
}
