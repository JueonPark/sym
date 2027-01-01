#include "reloc/bind/Tensor.h"

#include <algorithm>
#include <limits>

namespace reloc {
namespace {

TransferError fail(const char *code, std::string message) {
  return TransferError{code, std::move(message)};
}

// The legacy one-shot view and the binder share the same layout proof.
template <typename Layout>
std::variant<size_t, TransferError> requiredSpan(const Layout &view,
                                                 const char *what) {
  if (view.elementSize == 0)
    return fail("invalid_view", std::string(what) + " element size is zero");
  if (view.extents.empty())
    return fail("invalid_view", std::string(what) + " has rank zero");
  if (view.extents.size() != view.strides.size())
    return fail("invalid_view",
                std::string(what) + " extents/strides rank mismatch");
  if (view.kind == MemoryKind::Cuda && view.device < 0)
    return fail("invalid_view",
                std::string(what) + " CUDA view lacks a device ordinal");
  if (view.kind == MemoryKind::Host && view.device >= 0)
    return fail("invalid_view",
                std::string(what) + " host view declares a CUDA device");

  // Admitted subset: nonempty, non-negative strides, injective addressing.
  std::vector<std::pair<int64_t, int64_t>> axes; // (stride, extent), extent>1
  for (size_t k = 0; k < view.extents.size(); ++k) {
    if (view.extents[k] < 1)
      return fail("invalid_view",
                  std::string(what) + " has an extent below one");
    if (view.strides[k] < 0)
      return fail("unsupported_layout",
                  std::string(what) + " has a negative stride");
    if (view.extents[k] == 1)
      continue;
    if (view.strides[k] == 0)
      return fail("unsupported_layout",
                  std::string(what) + " broadcasts a stride of zero");
    axes.emplace_back(view.strides[k], view.extents[k]);
  }
  std::sort(axes.begin(), axes.end());
  int64_t span = 0; // largest element offset reachable so far
  for (const auto &[stride, extent] : axes) {
    if (stride <= span)
      return fail("unsupported_layout",
                  std::string(what) + " has overlapping strides");
    int64_t reach = 0;
    if (__builtin_mul_overflow(extent - 1, stride, &reach) ||
        __builtin_add_overflow(span, reach, &span))
      return fail("integer_overflow", std::string(what) + " span overflows");
  }
  size_t bytes;
  if (static_cast<uint64_t>(span) >= std::numeric_limits<size_t>::max() ||
      __builtin_mul_overflow(static_cast<size_t>(span) + 1, view.elementSize,
                             &bytes))
    return fail("integer_overflow", std::string(what) + " byte span overflows");
  return bytes;
}
} // namespace

std::variant<TensorSpec, TransferError>
bindTensor(TensorLayout layout, OffsetPolicy offsets, const char *role) {
  auto span = requiredSpan(layout, role);
  if (auto *error = std::get_if<TransferError>(&span))
    return *error;
  return TensorSpec(std::move(layout), std::get<size_t>(span), offsets);
}

std::variant<size_t, TransferError> viewSpanBytes(const BufferView &view,
                                                  const char *what) {
  if (!view.base)
    return fail("invalid_view", std::string(what) + " base pointer is null");
  auto span = requiredSpan(view, what);
  if (auto *error = std::get_if<TransferError>(&span))
    return *error;
  size_t last;
  if (__builtin_add_overflow(view.offsetBytes, std::get<size_t>(span), &last))
    return fail("integer_overflow", std::string(what) + " byte span overflows");
  if (last > view.capacityBytes)
    return fail("insufficient_capacity",
                std::string(what) + " needs " + std::to_string(last) +
                    " bytes from its allocation base but only " +
                    std::to_string(view.capacityBytes) + " are declared");
  return span;
}
} // namespace reloc
