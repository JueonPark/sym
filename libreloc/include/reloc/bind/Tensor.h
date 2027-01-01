//===- Tensor.h - checked tensor layouts ----------------------*- C++ -*-===//
#ifndef RELOC_BIND_TENSOR_H
#define RELOC_BIND_TENSOR_H

#include "reloc/Transfer.h"
#include <utility>

namespace reloc {

struct TensorLayout {
  std::vector<int64_t> extents, strides;
  uint32_t elementSize = 0;
  MemoryKind kind = MemoryKind::Host;
  int device = -1;
};

enum class OffsetPolicy { Allow, Zero };

/// A checked layout. The adapter also checks the framework dtype.
class TensorSpec {
public:
  const TensorLayout &layout() const { return layout_; }
  size_t spanBytes() const { return span_; }
  OffsetPolicy offsets() const { return offsets_; }

private:
  friend std::variant<TensorSpec, TransferError>
  bindTensor(TensorLayout, OffsetPolicy, const char *);
  TensorSpec(TensorLayout layout, size_t span, OffsetPolicy offsets)
      : layout_(std::move(layout)), span_(span), offsets_(offsets) {}
  TensorLayout layout_;
  size_t span_;
  OffsetPolicy offsets_;
};

std::variant<TensorSpec, TransferError>
bindTensor(TensorLayout layout, OffsetPolicy offsets = OffsetPolicy::Allow,
           const char *role = "tensor");

} // namespace reloc
#endif
