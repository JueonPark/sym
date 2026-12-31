#include "reloc/runtime/Storage.h"

namespace reloc {

std::optional<TransferError>
StorageChecks::add(const TensorSpec &spec, StorageBinding live, bool write) {
  if (!live.base)
    return TransferError{"invalid_view", "binding base pointer is null"};
  if (live.offsetBytes && spec.offsets() == OffsetPolicy::Zero)
    return TransferError{"invalid_view",
                         "binding requires zero storage offset"};
  size_t last;
  uintptr_t begin, end;
  if (__builtin_add_overflow(live.offsetBytes, spec.spanBytes(), &last) ||
      __builtin_add_overflow(live.base, live.offsetBytes, &begin) ||
      __builtin_add_overflow(begin, spec.spanBytes(), &end))
    return TransferError{"integer_overflow", "binding span overflows"};
  if (last > live.capacityBytes)
    return TransferError{"insufficient_capacity",
                         "binding does not fit storage"};
  const auto &layout = spec.layout();
  for (const auto &other : intervals_)
    if ((write || other.write) && layout.kind == other.kind &&
        (layout.kind == MemoryKind::Host || layout.device == other.device) &&
        begin < other.end && other.begin < end)
      return TransferError{"group_alias",
                           write && other.write
                               ? "group outputs must not overlap"
                               : "a group output aliases an input"};
  intervals_.push_back({begin, end, layout.kind, layout.device, write});
  return std::nullopt;
}

} // namespace reloc
