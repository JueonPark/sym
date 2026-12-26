// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// CHECK-LABEL: func.func @flags
// CHECK-SAME: reloc.storage_dtype = "bool"
// CHECK: reloc.plan_result
// CHECK-SAME: i8
// CHECK-NEXT: return
func.func @flags(%x: !sym.tensor<[N, 3], i8>) -> !sym.tensor<[3, N], i8> attributes {reloc.storage_dtype = "bool"} {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[N, 3], i8> -> !sym.tensor<[3, N], i8>
  return %0 : !sym.tensor<[3, N], i8>
}

// CHECK-LABEL: func.func @ids
// CHECK: reloc.plan_result
// CHECK-SAME: i64
// CHECK-NEXT: return
func.func @ids(%x: !sym.tensor<[2, 3], i64>) -> !sym.tensor<[3, 2], i64> {
  %0 = reloc.transpose %x perm [1, 0] : !sym.tensor<[2, 3], i64> -> !sym.tensor<[3, 2], i64>
  return %0 : !sym.tensor<[3, 2], i64>
}
