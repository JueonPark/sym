#include "reloc/bind/Placement.h"
#include "../Trace.h"
#include "../WindowInternal.h"
#include <cstring>

namespace reloc {
using namespace window_detail;
std::optional<std::string>
PlacementLayout::execute(const std::vector<BufferView> &inputs,
                         const BufferView &output, void *stream,
                         std::shared_ptr<void> owners) const {
  auto matches = [](const BufferView &view, const WindowTensor &tensor) {
    if (view.offsetBytes || view.extents != tensor.shape ||
        view.elementSize != tensor.width ||
        !validBuffer(reinterpret_cast<const void *>(view.base), tensor.bytes,
                     tensor) ||
        std::holds_alternative<TransferError>(viewSpanBytes(view, "placement")))
      return false;
    int64_t stride = 1;
    for (size_t i = tensor.shape.size(); i-- > 0;) {
      if (tensor.shape[i] > 1 && view.strides[i] != stride)
        return false;
      stride *= tensor.shape[i];
    }
    return true;
  };
  if (inputs.size() != sources.size() || !matches(output, destination))
    return "placement destination or source count mismatch";
  WindowProgram::Output out{reinterpret_cast<void *>(output.base),
                            static_cast<size_t>(destination.bytes)};
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input = inputs[i];
    if (input.kind != MemoryKind::Host || !matches(input, sources[i]))
      return "placement source descriptor mismatch";
    if (overlaps(out, reinterpret_cast<void *>(input.base), sources[i].bytes))
      return "placement destination overlaps a source";
  }
  if (output.kind == MemoryKind::Cuda) {
#ifdef RELOC_ENABLE_CUDA
    std::vector<uintptr_t> bases;
    bases.reserve(inputs.size());
    for (const auto &input : inputs)
      bases.push_back(input.base);
    return executeCuda(bases.data(), output.base, output.device, stream,
                       std::move(owners));
#else
    (void)stream;
    (void)owners;
    return "placement requires a CUDA build";
#endif
  }
  if (stack) {
    for (const auto &box : stack->fills)
      for (int64_t p = 0; p < box.planes; ++p)
        for (int64_t y = 0; y < box.rows; ++y)
          std::memset(
              reinterpret_cast<void *>(output.base + box.offset +
                                       (p * box.planeRows + y) * box.pitch),
              0, box.width);
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto [planes, rows, width] = regions[i];
    for (int64_t plane = 0; plane < planes; ++plane)
      for (int64_t row = 0; row < rows; ++row)
        std::memcpy(
            reinterpret_cast<void *>(output.base + prefixes[i] +
                                     (plane * rowCount + row) * rowPitch),
            reinterpret_cast<void *>(inputs[i].base +
                                     (plane * rows + row) * width),
            width);
  }
  return std::nullopt;
}

std::optional<std::string>
CompactPlacement::execute(const std::array<StorageBinding, 2> &inputs,
                          StorageBinding output, void *stream,
                          std::shared_ptr<void> owners) const {
  {
    detail::TraceRange range("placement.storage", 0);
    StorageChecks checks(3);
    if (auto error = checks.output(output_, output))
      return error->message;
    if (output.base % output_.layout().elementSize)
      return "unaligned compact destination";
    WindowProgram::Output out{reinterpret_cast<void *>(output.base),
                              output_.spanBytes()};
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (auto error = checks.input(inputs_[i], inputs[i]))
        return error->message;
      if (inputs[i].base % inputs_[i].layout().elementSize)
        return "unaligned compact source";
      // Preserve placement's address check even across host/device kinds.
      if (overlaps(out, reinterpret_cast<void *>(inputs[i].base),
                   inputs_[i].spanBytes()))
        return "placement destination overlaps a source";
    }
  }
#ifdef RELOC_ENABLE_CUDA
  const uintptr_t bases[]{inputs[0].base, inputs[1].base};
  return layout_.executeCuda(bases, output.base, output_.layout().device,
                             stream, std::move(owners));
#else
  (void)stream;
  (void)owners;
  return "placement requires a CUDA build";
#endif
}
} // namespace reloc
