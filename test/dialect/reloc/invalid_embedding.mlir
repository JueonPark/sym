// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @flattened(%w: !sym.tensor<[8, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[6, 4], f32> {
  // expected-error @below {{embedding result must have the ID shape followed by the row width}}
  %v = reloc.embedding %w, %i axis 0 : !sym.tensor<[8, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[6, 4], f32>
  return %v : !sym.tensor<[6, 4], f32>
}

// -----

func.func @width(%w: !sym.tensor<[8, 4], f32>, %i: !sym.tensor<[2, 3], i32>) -> !sym.tensor<[2, 3, 5], f32> {
  // expected-error @below {{embedding result must have the ID shape followed by the row width}}
  %v = reloc.embedding %w, %i axis 0 : !sym.tensor<[8, 4], f32>, !sym.tensor<[2, 3], i32> -> !sym.tensor<[2, 3, 5], f32>
  return %v : !sym.tensor<[2, 3, 5], f32>
}

// -----

func.func @axis(%w: !sym.tensor<[8, 4], f32>, %i: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[2, 3, 4], f32> {
  // expected-error @below {{embedding requires a matrix table, i32/i64 IDs and axis 0}}
  %v = reloc.embedding %w, %i axis 1 : !sym.tensor<[8, 4], f32>, !sym.tensor<[2, 3], i64> -> !sym.tensor<[2, 3, 4], f32>
  return %v : !sym.tensor<[2, 3, 4], f32>
}

// -----

func.func @dtype(%w: !sym.tensor<[8, 4], f32>, %i: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[2, 3, 4], f32> {
  // expected-error @below {{embedding requires a matrix table, i32/i64 IDs and axis 0}}
  %v = reloc.embedding %w, %i axis 0 : !sym.tensor<[8, 4], f32>, !sym.tensor<[2, 3], f32> -> !sym.tensor<[2, 3, 4], f32>
  return %v : !sym.tensor<[2, 3, 4], f32>
}
