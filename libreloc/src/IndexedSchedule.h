#ifndef RELOC_INDEXED_SCHEDULE_H
#define RELOC_INDEXED_SCHEDULE_H

#include "ChunkGeometry.h"
#include "DispatchScratch.h"
#include "reloc/Dispatch.h"
#include <string_view>

namespace reloc::dispatch {
/// The typed upload geometry used by both dispatch and the incumbent probe.
struct HostUpload {
  std::string_view pipeline;
  size_t target;
  detail::ChunkGeometry geometry;
  int buffers = 1;
};
HostUpload planHostUpload(const BoundPlan &wire, const TransferOptions &options,
                          unsigned threads);

/// Probe each candidate on its own copy of one admitted context. The wire
/// has the checked physical layout and the actual post-transform width.
std::vector<IndexedSchedule>
indexedSchedules(const BoundPlan &wire, const TransferOptions &options,
                 unsigned threads, int streams, ScratchLimits limits,
                 const std::vector<ScratchBlock> &blocks);

/// Rank one admitted request's controls and apply the choice to a
/// call-local copy of the options. Entry zero is the configured schedule.
IndexedDecision selectIndexedSchedule(const std::vector<IndexedSchedule> &plans,
                                      TransferOptions &execution);
} // namespace reloc::dispatch
#endif
