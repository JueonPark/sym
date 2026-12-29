#include "IndexedSchedule.h"

namespace reloc::dispatch {
namespace {
constexpr size_t MiB = 1 << 20;
constexpr size_t streamingLimit = 4 * MiB;

size_t streamTarget(size_t bytes) {
  return std::clamp<size_t>(bytes / 8, 128 << 10, MiB);
}

std::string_view streamExclusion(const BoundPlan &wire, unsigned threads) {
  if (threads < 2)
    return "workers";
  if (!wire.padRegions.empty())
    return "padding";
  if (size_t(wire.totalBytes) > streamingLimit)
    return "stream_limit";
  return {};
}

// Evaluate each candidate on a fresh snapshot. The CUDA arena uses the
// same reserveScratch operation with real releases and allocations.
void probe(IndexedSchedule &p, size_t slotBytes, const TransferOptions &options,
           ScratchLimits limits, std::vector<ScratchBlock> blocks) {
  size_t live = 0;
  for (const auto &b : blocks)
    if (__builtin_add_overflow(live, b.bytes, &live)) {
      p.exclusion = "overflow";
      return;
    }
  p.peakLiveBytes = live;
  for (size_t i = 0; i < p.buffers; ++i) {
    const auto slot =
        reserveScratch(blocks, live, limits, options, slotBytes, false,
                       [&](const ScratchBlock &b) { live -= b.bytes; });
    if (!slot.exclusion.empty()) {
      p.exclusion = slot.exclusion;
      return;
    }
    const auto &d = slot.staging;
    (d.pinned ? p.pinnedBytes : p.pageableBytes) += d.capacityBytes;
    if (d.reused) {
      ++p.reusedBuffers;
    } else {
      blocks.push_back({d.capacityBytes, false, d.pinned, true});
      live += d.capacityBytes;
      p.peakLiveBytes = std::max(p.peakLiveBytes, live);
    }
  }
  // Only completion makes the reserved blocks eligible for eviction.
  for (auto &b : blocks)
    b.busy = false;
  trimScratch(
      blocks, [&] { return live > limits.retained; },
      [&](const ScratchBlock &b) { live -= b.bytes; });
  p.retainedBytes = live;
}
} // namespace

HostUpload planHostUpload(const BoundPlan &wire, const TransferOptions &options,
                          unsigned threads) {
  const size_t bytes = wire.totalBytes;
  if (!options.pipelineTypedH2D)
    return {"whole_disabled", bytes, {}};
  if (!options.chunkSizeOverride && streamExclusion(wire, threads).empty() &&
      (!options.maxScratchBytes || bytes <= options.maxScratchBytes)) {
    const auto target = streamTarget(bytes);
    auto schedule = detail::chunkGeometry(wire, 1, target);
    if (schedule.covers(bytes) && schedule.count() > 1)
      return {"streamed", target, schedule};
  }
  // Keep the original typed default, independent of ring size. Physical
  // rows are indivisible even when the caller requests a smaller target.
  size_t target = options.chunkSizeOverride;
  if (!target)
    target = bytes <= kMinChunkBytes
                 ? bytes
                 : std::clamp<size_t>(bytes / 32, MiB, kMaxChunkBytes);
  auto schedule = detail::chunkGeometry(wire, 2, target);
  if (!schedule.covers(bytes))
    return {"whole_non_partitionable", bytes, {}};
  if (schedule.count() == 1)
    return {"whole_single_chunk", bytes, {}};
  const auto buffers =
      std::min<size_t>(std::max(1, options.nBuffers), schedule.count());
  return {"chunked", target, schedule, static_cast<int>(buffers)};
}

std::vector<IndexedSchedule>
indexedSchedules(const BoundPlan &wire, const TransferOptions &options,
                 unsigned threads, int streams, ScratchLimits limits,
                 const std::vector<ScratchBlock> &blocks) {
  const size_t bytes = wire.totalBytes;
  std::vector<IndexedSchedule> result;
  auto add = [&](std::string_view mode, size_t target, size_t buffers,
                 const detail::ChunkGeometry *schedule,
                 std::string_view exclusion = {}) {
    if (std::any_of(result.begin(), result.end(), [&](const auto &p) {
          return p.mode == mode && p.targetBytes == target &&
                 p.buffers == buffers;
        }))
      return;
    auto &p = result.emplace_back();
    p.mode = mode;
    p.targetBytes = target;
    p.buffers = buffers;
    p.threads = threads;
    p.streams = 1;
    if (streams < 1) {
      p.exclusion = "streams";
      return;
    }
    if (!exclusion.empty()) {
      p.exclusion = exclusion;
      return;
    }
    if (schedule) {
      if (!schedule->covers(bytes)) {
        p.exclusion = "non_partitionable";
        return;
      }
      if (schedule->count() < 2) {
        p.exclusion = "single_chunk";
        return;
      }
      p.chunks = schedule->count();
      p.chunkBytes = schedule->maxChunkBytes;
      p.tailBytes = bytes - (p.chunks - 1) * p.chunkBytes;
      if (mode == "chunked")
        p.streams = std::min<size_t>(streams, p.chunks);
    } else {
      p.chunks = 1;
      p.chunkBytes = p.tailBytes = bytes;
    }
    probe(p, mode == "chunked" ? p.chunkBytes : bytes, options, limits, blocks);
  };

  auto current = planHostUpload(wire, options, threads);
  if (current.pipeline == "chunked")
    add("chunked", current.target, current.buffers, &current.geometry);
  else if (current.pipeline == "streamed")
    add("streamed", current.target, 1, &current.geometry);
  add("whole", bytes, 1, nullptr);
  if (current.pipeline != "streamed") {
    const auto target = streamTarget(bytes);
    auto reason = streamExclusion(wire, threads);
    if (!reason.empty())
      add("streamed", target, 1, nullptr, reason);
    else {
      const auto schedule = detail::chunkGeometry(wire, 1, target);
      add("streamed", target, 1, &schedule);
    }
  }
  // A bounded, unranked set of controls. Include one narrow target when
  // the context cannot afford the smallest nominal slot.
  const auto limit = limits.effectiveLive(options);
  for (size_t target : {MiB, 2 * MiB, 4 * MiB, 8 * MiB,
                        limit && limit < MiB ? limit : size_t(0)}) {
    if (!target)
      continue;
    const auto schedule = detail::chunkGeometry(wire, 2, target);
    add("chunked", target, 1, &schedule);
    if (options.nBuffers > 1)
      add("chunked", target, 2, &schedule);
  }
  return result;
}
} // namespace reloc::dispatch
