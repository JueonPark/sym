// RUN: python3 %S/window_check.py sym-reloc-export
// RUN: sym-opt --reloc-fold %s | FileCheck %s
// RUN: sym-opt --reloc-fold %s | sym-opt --reloc-fold | FileCheck %s

// x[1:-2:2].transpose(0, 1) reads x[1 + 2*j, i] at output [i,j].
// CHECK-LABEL: func.func @step_transpose
// CHECK-NOT: reloc.transpose
// CHECK: reloc.window_plan_result %{{.*}} base 6 plan(#reloc.plan<
// CHECK-SAME: src = tensor<[11, 6], f32>, dst = tensor<[6, 4], f32>
// CHECK-SAME: extent = 6, src_stride = 1, dst_stride = 4
// CHECK-SAME: extent = 4, src_stride = 12, dst_stride = 1
func.func @step_transpose(%x: !sym.tensor<[11, 6], f32>) -> !sym.tensor<[6, 4], f32> {
  %0 = reloc.window %x axis 0 start 1 count 4 step 2 : !sym.tensor<[11, 6], f32> -> !sym.tensor<[4, 6], f32>
  %1 = reloc.transpose %0 perm [1, 0] : !sym.tensor<[4, 6], f32> -> !sym.tensor<[6, 4], f32>
  return %1 : !sym.tensor<[6, 4], f32>
}

// Python x[1::2, 2::3] selects the two axes independently.
// CHECK-LABEL: func.func @slice_two_axes
// CHECK: reloc.window_plan_result %{{.*}} base 8
// CHECK-SAME: extent = 5, src_stride = 12, dst_stride = 2
// CHECK-SAME: extent = 2, src_stride = 3, dst_stride = 1
func.func @slice_two_axes(%x: !sym.tensor<[11, 6], f32>) -> !sym.tensor<[5, 2], f32> {
  %0 = reloc.window %x axis 0 start 1 count 5 step 2 : !sym.tensor<[11, 6], f32> -> !sym.tensor<[5, 6], f32>
  %1 = reloc.window %0 axis 1 start 2 count 2 step 3 : !sym.tensor<[5, 6], f32> -> !sym.tensor<[5, 2], f32>
  return %1 : !sym.tensor<[5, 2], f32>
}

// x.select(1, 2) fixes the middle coordinate and removes only that axis.
// CHECK-LABEL: func.func @select_plane
// CHECK: reloc.window_plan_result %{{.*}} base 12
// CHECK-SAME: src = tensor<[5, 4, 6], f32>, dst = tensor<[5, 6], f32>
// CHECK-SAME: extent = 5, src_stride = 24, dst_stride = 6
// CHECK-SAME: extent = 6, src_stride = 1, dst_stride = 1
func.func @select_plane(%x: !sym.tensor<[5, 4, 6], f32>) -> !sym.tensor<[5, 6], f32> {
  %0 = reloc.window %x axis 1 start 2 count 1 step 1 : !sym.tensor<[5, 4, 6], f32> -> !sym.tensor<[5, 1, 6], f32>
  %1 = reloc.reshape %0 to [5, 6] : !sym.tensor<[5, 1, 6], f32> -> !sym.tensor<[5, 6], f32>
  return %1 : !sym.tensor<[5, 6], f32>
}

// The selected row has one coordinate, so its stride 5 is never used.
// CHECK-LABEL: func.func @select_odd
// CHECK: reloc.window_plan_result %{{.*}} base 5
// CHECK-SAME: extent = 3, src_stride = 2, dst_stride = 1
func.func @select_odd(%x: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[3], f32> {
  %0 = reloc.window %x axis 1 start 0 count 3 step 2 : !sym.tensor<[2, 5], f32> -> !sym.tensor<[2, 3], f32>
  %1 = reloc.window %0 axis 0 start 1 count 1 step 1 : !sym.tensor<[2, 3], f32> -> !sym.tensor<[1, 3], f32>
  %2 = reloc.reshape %1 to [3] : !sym.tensor<[1, 3], f32> -> !sym.tensor<[3], f32>
  return %2 : !sym.tensor<[3], f32>
}

// Two rows actually cross the gap. A flat stride of 2 would skip element 5.
// CHECK-LABEL: func.func @cannot_flatten_odd
// CHECK: reloc.window
// CHECK: reloc.reshape
func.func @cannot_flatten_odd(%x: !sym.tensor<[2, 5], f32>) -> !sym.tensor<[6], f32> {
  %0 = reloc.window %x axis 1 start 0 count 3 step 2 : !sym.tensor<[2, 5], f32> -> !sym.tensor<[2, 3], f32>
  %1 = reloc.reshape %0 to [6] : !sym.tensor<[2, 3], f32> -> !sym.tensor<[6], f32>
  return %1 : !sym.tensor<[6], f32>
}

// CHECK-LABEL: func.func @nested
// CHECK: reloc.window_plan_result %{{.*}} base 3
// CHECK-SAME: extent = 2, src_stride = 6, dst_stride = 1
func.func @nested(%x: !sym.tensor<[17], f32>) -> !sym.tensor<[2], f32> {
  %0 = reloc.window %x axis 0 start 1 count 8 step 2 : !sym.tensor<[17], f32> -> !sym.tensor<[8], f32>
  %1 = reloc.window %0 axis 0 start 1 count 2 step 3 : !sym.tensor<[8], f32> -> !sym.tensor<[2], f32>
  return %1 : !sym.tensor<[2], f32>
}

// A dense suffix can coalesce but must never become a full-buffer alias.
// CHECK-LABEL: func.func @coalesce
// CHECK: reloc.window_plan_result %{{.*}} base 3
// CHECK-SAME: dst = tensor<[6], f32>
// CHECK-SAME: no_copy = false
func.func @coalesce(%x: !sym.tensor<[3, 3], f32>) -> !sym.tensor<[2, 3], f32> {
  %0 = reloc.window %x axis 0 start 1 count 2 step 1 : !sym.tensor<[3, 3], f32> -> !sym.tensor<[2, 3], f32>
  return %0 : !sym.tensor<[2, 3], f32>
}

// CHECK-LABEL: func.func @value_order
// CHECK: reloc.window_plan_result %{{.*}} base 1 plan(#reloc.typed_plan<
// CHECK-SAME: src_stride = 2
// CHECK-SAME: cast ieee_rne : f32 -> f16
// CHECK-SAME: cast exact : f16 -> f32
// CHECK-SAME: fills = [
// CHECK-SAME: stage = 0
func.func @value_order(%x: !sym.tensor<[7], f32>) -> !sym.tensor<[6], f32> {
  %0 = reloc.window %x axis 0 start 1 count 3 step 2 : !sym.tensor<[7], f32> -> !sym.tensor<[3], f32>
  %1 = reloc.pad %0 axis 0 lo 2 hi 1 value (1.5 : f32) : !sym.tensor<[3], f32> -> !sym.tensor<[6], f32>
  %2 = reloc.cast %1 policy ieee_rne : !sym.tensor<[6], f32> -> !sym.tensor<[6], f16>
  %3 = reloc.cast %2 policy exact : !sym.tensor<[6], f16> -> !sym.tensor<[6], f32>
  return %3 : !sym.tensor<[6], f32>
}

// CHECK-LABEL: func.func @channel
// CHECK: reloc.window_plan_result %{{.*}} base 1
// CHECK-SAME: channel = (d0, d1) -> (d0 * 2 + 1)
func.func @channel(%x: !sym.tensor<[2, 6], f32>) -> !sym.tensor<[3, 2], i8> {
  %0 = reloc.quantize %x axis 1 scale(#reloc.binding<"s" : [6], f32>) policy symmetric_rne : !sym.tensor<[2, 6], f32> -> !sym.tensor<[2, 6], i8>
  %1 = reloc.transpose %0 perm [1, 0] : !sym.tensor<[2, 6], i8> -> !sym.tensor<[6, 2], i8>
  %2 = reloc.window %1 axis 0 start 1 count 3 step 2 : !sym.tensor<[6, 2], i8> -> !sym.tensor<[3, 2], i8>
  return %2 : !sym.tensor<[3, 2], i8>
}

// CHECK-LABEL: func.func @inside
// CHECK: reloc.window_plan_result %{{.*}} base 1
// CHECK-NOT: pad_fill
func.func @inside(%x: !sym.tensor<[6], f32>) -> !sym.tensor<[3], f32> {
  %0 = reloc.pad %x axis 0 lo 2 hi 1 value (1.0 : f32) : !sym.tensor<[6], f32> -> !sym.tensor<[9], f32>
  %1 = reloc.window %0 axis 0 start 3 count 3 step 2 : !sym.tensor<[9], f32> -> !sym.tensor<[3], f32>
  return %1 : !sym.tensor<[3], f32>
}

// CHECK-LABEL: func.func @crosses_fill
// CHECK: reloc.pad
// CHECK-SAME: reloc.fallback_reason = "window_crosses_fill"
// CHECK: reloc.window
// CHECK-SAME: reloc.fallback_reason = "window_crosses_fill"
func.func @crosses_fill(%x: !sym.tensor<[6], f32>) -> !sym.tensor<[3], f32> {
  %0 = reloc.pad %x axis 0 lo 2 hi 1 value (1.0 : f32) : !sym.tensor<[6], f32> -> !sym.tensor<[9], f32>
  %1 = reloc.window %0 axis 0 start 1 count 3 step 2 : !sym.tensor<[9], f32> -> !sym.tensor<[3], f32>
  return %1 : !sym.tensor<[3], f32>
}

// CHECK-LABEL: func.func @unproved
// CHECK: reloc.window
// CHECK-SAME: reloc.fallback_reason = "window_bounds"
func.func @unproved(%x: !sym.tensor<[N], f32>) -> !sym.tensor<[3], f32> {
  %0 = reloc.window %x axis 0 start 1 count 3 step 2 : !sym.tensor<[N], f32> -> !sym.tensor<[3], f32>
  return %0 : !sym.tensor<[3], f32>
}

// CHECK-LABEL: func.func @fill_order
// CHECK: reloc.window
// CHECK-SAME: reloc.fallback_reason = "window_fill_order"
// CHECK-NOT: reloc.window_plan_result
func.func @fill_order(%x: !sym.tensor<[4, 3], f32>) -> !sym.tensor<[3, 4], f32> {
  %0 = reloc.window %x axis 0 start 0 count 2 step 2 : !sym.tensor<[4, 3], f32> -> !sym.tensor<[2, 3], f32>
  %1 = reloc.pad %0 axis 0 lo 1 hi 0 value (1.0 : f32) : !sym.tensor<[2, 3], f32> -> !sym.tensor<[3, 3], f32>
  %2 = reloc.pad %1 axis 1 lo 1 hi 0 value (2.0 : f32) : !sym.tensor<[3, 3], f32> -> !sym.tensor<[3, 4], f32>
  return %2 : !sym.tensor<[3, 4], f32>
}

// CHECK-LABEL: func.func @stride_overflow
// CHECK: reloc.window
// CHECK-SAME: reloc.fallback_reason = "window_overflow"
func.func @stride_overflow(%x: !sym.tensor<[2, 3], f32>) -> !sym.tensor<[1, 3], f32> {
  %0 = reloc.window %x axis 0 start 1 count 1 step 9223372036854775807 : !sym.tensor<[2, 3], f32> -> !sym.tensor<[1, 3], f32>
  return %0 : !sym.tensor<[1, 3], f32>
}
