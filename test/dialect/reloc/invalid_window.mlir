// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @bad_axis(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{window axis out of range}}
  %0 = reloc.window %x axis 1 start 0 count 3 step 2 : !sym.tensor<[8], f32> -> !sym.tensor<[3], f32>
  return %0 : !sym.tensor<[3], f32>
}

// -----

func.func @bad_step(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{expected nonnegative start and positive count and step}}
  %0 = reloc.window %x axis 0 start 0 count 3 step 0 : !sym.tensor<[8], f32> -> !sym.tensor<[3], f32>
  return %0 : !sym.tensor<[3], f32>
}

// -----

func.func @outside(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[3], f32> {
  // expected-error @below {{last window index is outside the selected dimension}}
  %0 = reloc.window %x axis 0 start 4 count 3 step 2 : !sym.tensor<[8], f32> -> !sym.tensor<[3], f32>
  return %0 : !sym.tensor<[3], f32>
}

// -----

func.func @overflow(%x: !sym.tensor<[N], f32>) -> !sym.tensor<[2], f32> {
  // expected-error @below {{last window index overflows i64}}
  %0 = reloc.window %x axis 0 start 1 count 2 step 9223372036854775807 : !sym.tensor<[N], f32> -> !sym.tensor<[2], f32>
  return %0 : !sym.tensor<[2], f32>
}

// -----

func.func @wrong_shape(%x: !sym.tensor<[8, 2], f32>) -> !sym.tensor<[3, 3], f32> {
  // expected-error @below {{window result extent mismatch at axis 1}}
  %0 = reloc.window %x axis 0 start 0 count 3 step 2 : !sym.tensor<[8, 2], f32> -> !sym.tensor<[3, 3], f32>
  return %0 : !sym.tensor<[3, 3], f32>
}

// -----

func.func @bad_base(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[4], f32> {
  // expected-error @below {{window read exceeds the source allocation}}
  %0 = reloc.window_plan_result %x base 2 plan(#reloc.plan<src = tensor<[8], f32>, dst = tensor<[4], f32>, perm = [0], axes = [{name = "d0", extent = 4, src_stride = 2, dst_stride = 1}], constraints = {contiguous = [false], no_copy = false}, inverse = affine_map<(d0) -> (d0)>>) : !sym.tensor<[8], f32> -> !sym.tensor<[4], f32>
  return %0 : !sym.tensor<[4], f32>
}

// -----

func.func @alias(%x: !sym.tensor<[8], f32>) -> !sym.tensor<[4], f32> {
  // expected-error @below {{expected a materialized window with dense endpoints}}
  %0 = reloc.window_plan_result %x base 1 plan(#reloc.plan<src = tensor<[8], f32>, dst = tensor<[4], f32>, perm = [0], axes = [{name = "d0", extent = 4, src_stride = 1, dst_stride = 1}], constraints = {contiguous = [true], no_copy = true}, inverse = affine_map<(d0) -> (d0)>>) : !sym.tensor<[8], f32> -> !sym.tensor<[4], f32>
  return %0 : !sym.tensor<[4], f32>
}
