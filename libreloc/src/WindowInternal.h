#ifndef RELOC_SRC_WINDOWINTERNAL_H
#define RELOC_SRC_WINDOWINTERNAL_H

#include "reloc/Window.h"

namespace reloc::window_detail {
inline bool footprint(WindowTensor &tensor) {
  int64_t bytes = tensor.width;
  for (auto extent : tensor.shape)
    if (extent <= 0 || __builtin_mul_overflow(bytes, extent, &bytes))
      return false;
  tensor.bytes = bytes;
  return true;
}

inline bool validBuffer(const void *ptr, size_t bytes,
                        const WindowTensor &tensor) {
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  return ptr && bytes == static_cast<uint64_t>(tensor.bytes) &&
         address % tensor.width == 0 && bytes <= UINTPTR_MAX - address;
}

inline bool overlaps(WindowProgram::Output a, const void *data, size_t size) {
  auto start = reinterpret_cast<uintptr_t>(a.data);
  auto other = reinterpret_cast<uintptr_t>(data);
  return start < other + size && other < start + a.bytes;
}
} // namespace reloc::window_detail
#endif
