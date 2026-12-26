// RUN: sym-opt --split-input-file --verify-diagnostics %s

func.func @bad0(%x: !sym.tensor<[2, 3], f16>, %m: !sym.tensor<[4], i1>) -> !sym.tensor<[2, 3], f16> {
  // expected-error @+1 {{mask cannot broadcast to source shape}}
  %0 = reloc.masked_fill %x, %m bits 0 : !sym.tensor<[2, 3], f16>, !sym.tensor<[4], i1> -> !sym.tensor<[2, 3], f16>
  return %0 : !sym.tensor<[2, 3], f16>
}

// -----

func.func @bad1(%x: !sym.tensor<[2, 3], f16>, %m: !sym.tensor<[3], i1>) -> !sym.tensor<[2, 3], f16> {
  // expected-error @+1 {{fill bits exceed the element width}}
  %0 = reloc.masked_fill %x, %m bits 65536 : !sym.tensor<[2, 3], f16>, !sym.tensor<[3], i1> -> !sym.tensor<[2, 3], f16>
  return %0 : !sym.tensor<[2, 3], f16>
}

// -----

func.func @bad2(%x: !sym.tensor<[2, 3], f16>, %m: !sym.tensor<[3], i8>) -> !sym.tensor<[2, 3], f16> {
  // expected-error @+1 {{expected a positive-rank i1 mask}}
  %0 = reloc.masked_fill %x, %m bits 0 : !sym.tensor<[2, 3], f16>, !sym.tensor<[3], i8> -> !sym.tensor<[2, 3], f16>
  return %0 : !sym.tensor<[2, 3], f16>
}

// -----

func.func @bad3(%x: !sym.tensor<[2, 3], f16>, %m: !sym.tensor<[3], i1>) -> !sym.tensor<[2, 3], f16> {
  // expected-error @+1 {{host mask strides disagree with broadcast}}
  %0 = reloc.masked_fill_plan %x, %m host_mask [1, 1] bits 0 : !sym.tensor<[2, 3], f16>, !sym.tensor<[3], i1> -> !sym.tensor<[2, 3], f16>
  return %0 : !sym.tensor<[2, 3], f16>
}
