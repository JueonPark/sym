// RUN: sym-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{expected one i8 input and one i8 result for byte storage}}
func.func @packed(%x: !sym.tensor<[2], i1>) -> !sym.tensor<[2], i1> attributes {reloc.storage_dtype = "bool"} {
  return %x : !sym.tensor<[2], i1>
}

// -----

// expected-error @+1 {{expected bool or uint8 storage dtype}}
func.func @renamed(%x: !sym.tensor<[2], i8>) -> !sym.tensor<[2], i8> attributes {reloc.storage_dtype = "int64"} {
  return %x : !sym.tensor<[2], i8>
}
