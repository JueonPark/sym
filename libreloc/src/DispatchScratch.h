// Scratch admission shared by the CUDA allocator and indexed schedule probes.
#ifndef RELOC_DISPATCH_SCRATCH_H
#define RELOC_DISPATCH_SCRATCH_H

#include "reloc/Transfer.h"
#include <algorithm>
#include <limits>
#include <string_view>

namespace reloc::dispatch {
struct ScratchBlock {
  size_t bytes;
  bool device, pinned, busy;
};

struct ScratchLimits {
  size_t retained, live; // Zero live means unlimited.

  size_t effectiveLive(const TransferOptions &options) const {
    if (!options.maxScratchBytes)
      return live;
    return live ? std::min(live, options.maxScratchBytes)
                : options.maxScratchBytes;
  }
};

struct ScratchReservation {
  StagingDecision staging;
  size_t index = 0; // Existing busy slot on reuse, append position otherwise.
  std::string_view exclusion;
};

/// Evict in allocation order, updating the live total after each release.
/// Keep the original order among survivors for best-fit ties and finish().
template <class Block, class NeedsSpace, class Release>
void trimScratch(std::vector<Block> &blocks, NeedsSpace needsSpace,
                 Release release) {
  auto keep = blocks.begin();
  for (auto it = blocks.begin(); it != blocks.end(); ++it) {
    if (!it->busy && needsSpace()) {
      release(*it);
      continue;
    }
    if (keep != it)
      *keep = *it;
    ++keep;
  }
  blocks.erase(keep, blocks.end());
}

/// Mark a best-fit block busy, or evict idle blocks and size a new one.
/// Release subtracts the evicted capacity from live. The caller appends a
/// new block only after allocation succeeds. A pool slot is never recycled
/// here until the previous dispatch's completion has been established.
template <class Block, class Release>
ScratchReservation reserveScratch(std::vector<Block> &blocks, size_t &live,
                                  ScratchLimits limits,
                                  const TransferOptions &options, size_t bytes,
                                  bool device, Release release) {
  const size_t limit = limits.effectiveLive(options);
  auto fits = [](size_t used, size_t extra, size_t cap) {
    return used <= cap && extra <= cap - used;
  };
  size_t busy = 0;
  for (const auto &b : blocks)
    if (b.busy)
      busy += b.bytes; // Subset of checked live capacity.
  ScratchReservation result;
  auto &d = result.staging;
  d = selectStaging(options, bytes, fits(busy, bytes, limits.retained));
  d.pinned &= !device;
  d.buffers = 1;
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto &b = blocks[i];
    if (!b.busy && b.device == device && b.pinned == d.pinned &&
        b.bytes >= bytes &&
        (!d.pinned || options.pinning != PinningPolicy::Auto ||
         fits(busy, b.bytes, limits.retained)) &&
        (!d.reused || b.bytes < d.capacityBytes)) {
      d.reused = true;
      d.capacityBytes = b.bytes;
      result.index = i;
    }
  }
  if (d.reused) {
    blocks[result.index].busy = true;
    d.retentionEligible = fits(busy, d.capacityBytes, limits.retained);
    return result;
  }

  // Grow by 12.5%, rounded to 256 KiB. Pinning depends on the requested
  // wire size, before growth. Prefer dropping idle blocks to losing slack.
  size_t capacity = bytes;
  constexpr size_t quantum = size_t(256) << 10;
  if (bytes >= (size_t(1) << 20) &&
      bytes <= std::numeric_limits<size_t>::max() - bytes / 8 - quantum) {
    const size_t grown =
        ((bytes + bytes / 8 + quantum - 1) / quantum) * quantum;
    if (fits(busy, grown, limits.retained) && (!limit || grown <= limit))
      capacity = grown;
  }
  trimScratch(
      blocks,
      [&] {
        return !fits(live, capacity, limits.retained) ||
               (limit && !fits(live, capacity, limit));
      },
      release);
  if (limit && !fits(live, capacity, limit))
    capacity = bytes;
  if (limit && !fits(live, capacity, limit))
    result.exclusion = "live_limit";
  else if (!fits(live, capacity, std::numeric_limits<size_t>::max()))
    result.exclusion = "overflow";
  d.capacityBytes = capacity;
  d.retentionEligible = fits(busy, capacity, limits.retained);
  result.index = blocks.size();
  return result;
}
} // namespace reloc::dispatch
#endif
