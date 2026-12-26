// RUN: sym-opt --split-input-file --verify-diagnostics %s

// expected-error @below {{binding descriptors disagree with function signature}}
func.func private @wrong_type(!sym.tensor<[N], f32>) -> !sym.tensor<[N], f32> attributes {
  reloc.contract = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f16>], outputs = [#reloc.tensor_desc<[N], f32>], guards = []>}

// -----

// expected-error @below {{binding descriptors disagree with function signature}}
func.func private @missing_result(!sym.tensor<[N], f32>) -> (!sym.tensor<[N], f32>, !sym.tensor<[N], f32>) attributes {
  reloc.contract = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[N], f32>], guards = []>}

// -----

// expected-error @below {{no input extent binds symbol M}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32, offset = M + 1>], outputs = [#reloc.tensor_desc<[N], f32>], guards = []>

// -----

// expected-error @below {{no input extent binds symbol K}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[N], f32>], guards = [#reloc.guard<lt, N, K>]>

// -----

// expected-error @below {{expected eq, le or lt guard predicate}}
#bad = #reloc.guard<unknown, 1, 2>

// -----

// expected-error @below {{statically false binding guard}}
#bad = #reloc.guard<lt, 2, 2>

// -----

// expected-error @below {{cannot prove non-overlapping output strides}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[4], f32, strides = [0]>], guards = []>

// -----

// expected-error @below {{binding divisor must be a positive constant}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[N floordiv N], f32>], guards = []>

// -----

// expected-error @below {{expected positive extents and nonnegative strides and offset}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32, offset = -1>], outputs = [#reloc.tensor_desc<[N], f32>], guards = []>

// -----

// expected-error @below {{expected a relocation guard}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[N], f32>], guards = [42]>

// -----

// expected-error @below {{cannot prove non-overlapping output strides}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[N], f32>], outputs = [#reloc.tensor_desc<[4, 4], f32, strides = [2, 4]>], guards = []>

// -----

// expected-error @below {{binding byte count overflows i64}}
#bad = #reloc.contract<inputs = [#reloc.tensor_desc<[2], f32, offset = 2305843009213693952>], outputs = [#reloc.tensor_desc<[2], f32>], guards = []>
