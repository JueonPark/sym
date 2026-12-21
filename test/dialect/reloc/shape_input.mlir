// RUN: sym-opt --reloc-fold %s | FileCheck %s
// The second tensor only binds dimensions. No payload is read from it.
// CHECK-LABEL: func.func @pad_to_width
// CHECK: reloc.plan_result %{{.*}} plan(#reloc.plan<
// CHECK-SAME: dst_axis = 1, lo = 0, hi = -1 * w + target
// CHECK-SAME: runtime_pad_check
func.func @pad_to_width(%x: !sym.tensor<["h", "w"], f32>, %sizes: !sym.tensor<["target"], i64> {reloc.shape_input}) -> !sym.tensor<["h", ("w" + ((-1 * "w") + "target"))], f32> attributes {
  reloc.contract = #reloc.contract<inputs = [#reloc.tensor_desc<["h", "w"], f32>, #reloc.tensor_desc<["target"], i64>], outputs = [#reloc.tensor_desc<["h", ("w" + ((-1 * "w") + "target"))], f32>], guards = []>
} {
  %p = reloc.pad %x axis 1 lo 0 hi ((-1 * w) + target) value (3.5 : f32) : !sym.tensor<["h", "w"], f32> -> !sym.tensor<["h", ("w" + ((-1 * "w") + "target"))], f32>
  return %p : !sym.tensor<["h", ("w" + ((-1 * "w") + "target"))], f32>
}
