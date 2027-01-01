//===- Placement.h - compact H2D placement ---------------------*- C++ -*-===//
#ifndef RELOC_BIND_PLACEMENT_H
#define RELOC_BIND_PLACEMENT_H

#include "reloc/Window.h"
#include "reloc/runtime/Storage.h"
#include <array>

namespace reloc {
/// The compact stack binder proves two ordered, contiguous uploads covering
/// one flat destination. Only allocation addresses and capacity vary per call.
class CompactPlacement {
public:
  static std::variant<CompactPlacement, BindError>
  bind(const PlacementLayout &layout, int device, size_t scratchBytes);

  const TensorSpec &input(size_t i) const { return inputs_.at(i); }
  const TensorSpec &output() const { return output_; }
  std::optional<std::string>
  execute(const std::array<StorageBinding, 2> &inputs, StorageBinding output,
          void *stream, std::shared_ptr<void> owners) const;

private:
  CompactPlacement(const PlacementLayout &layout,
                   std::array<TensorSpec, 2> inputs, TensorSpec output)
      : layout_(layout), inputs_(std::move(inputs)),
        output_(std::move(output)) {}
  PlacementLayout layout_;
  std::array<TensorSpec, 2> inputs_;
  TensorSpec output_;
};
} // namespace reloc
#endif
