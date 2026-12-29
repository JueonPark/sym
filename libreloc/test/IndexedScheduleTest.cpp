#include "../src/IndexedSchedule.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <limits>

namespace reloc::dispatch {
namespace {
constexpr size_t MiB = 1 << 20;

BoundPlan wire(int64_t rows, int64_t columns = 100) {
  BoundPlan w;
  w.extents = {rows, columns};
  w.dstStrides = {columns, 1};
  w.elementSize = 2;
  w.totalBytes = rows * columns * 2;
  return w;
}

TEST(IndexedSelection, CostsAccountForOverlapAndTailOnce) {
  auto parsed = costmodel::CostModel::parse(
      "# costmodel calibration v0\nindexed.pinned.t4.producer_gbps 10\n"
      "indexed.pinned.h2d_gbps 5\nindexed.pinned.submit_us 10\n"
      "indexed.pinned.t4.dispatch_us 0\n");
  TransferOptions opts;
  opts.indexedCalibration = &std::get<costmodel::CostModel>(parsed);
  opts.chunkSizeOverride = 1000000;
  auto estimate = [&](int buffers, int rows) {
    opts.nBuffers = buffers;
    auto plans = indexedSchedules(wire(rows, 1000), opts, 4, 1, {0, 0}, {});
    return selectIndexedSchedule(plans, opts);
  };
  const auto d = estimate(2, 1500);
  EXPECT_EQ(d.evidence, "calibrated");
  EXPECT_EQ(d.reason, "explicit_chunk");
  EXPECT_DOUBLE_EQ(d.producerUs, 300);
  EXPECT_DOUBLE_EQ(d.submitUs, 30);
  EXPECT_DOUBLE_EQ(d.copyUs, 600);
  EXPECT_DOUBLE_EQ(d.estimateUs, 710);
  EXPECT_DOUBLE_EQ(estimate(1, 1500).estimateUs, 930);
  EXPECT_DOUBLE_EQ(estimate(2, 1250).estimateUs, 610);
}

TEST(IndexedSelection, SelectsOnceAndLeavesOverridesAlone) {
  auto choose = [](TransferOptions options, size_t cap, unsigned threads) {
    auto plans =
        indexedSchedules(wire(1024, 1024), options, threads, 1, {cap, cap}, {});
    auto decision = selectIndexedSchedule(plans, options);
    return std::make_pair(decision, options);
  };
  TransferOptions opts;
  auto [stream, streamOptions] = choose(opts, 4 * MiB, 8);
  EXPECT_EQ(stream.selected.mode, "streamed");
  EXPECT_EQ(streamOptions.chunkSizeOverride, 0u);
  // One worker still permits overlap with DMA through a two-slot ring.
  EXPECT_NE(choose(opts, 4 * MiB, 1).first.selected.mode, "streamed");
  auto [bounded, ring] = choose(opts, MiB, 8);
  EXPECT_EQ(bounded.reason, "incumbent_excluded");
  EXPECT_EQ(ring.chunkSizeOverride, MiB);
  EXPECT_EQ(ring.nBuffers, 1);
  EXPECT_EQ(choose(opts, 1024, 8).first.reason, "no_feasible_schedule");
  opts.chunkSizeOverride = 512 * 1024;
  opts.nBuffers = 2;
  auto [fixed, same] = choose(opts, 512 * 1024, 8);
  EXPECT_EQ(fixed.reason, "explicit_chunk");
  EXPECT_EQ(fixed.selected.exclusion, "live_limit");
  EXPECT_EQ(same.chunkSizeOverride, opts.chunkSizeOverride);
  EXPECT_EQ(same.nBuffers, 2);
  opts.pipelineTypedH2D = false;
  EXPECT_EQ(choose(opts, MiB, 8).first.reason, "explicit_whole");
}

TEST(IndexedSelection, MatchedCalibrationCanChangeTheChoice) {
  auto parsed = costmodel::CostModel::parse(
      "# costmodel calibration v0\nindexed.pinned.submit_us 10000\n");
  TransferOptions opts;
  auto plans =
      indexedSchedules(wire(122177), opts, 8, 1, {32 * MiB, 32 * MiB}, {});
  opts.indexedCalibration = &std::get<costmodel::CostModel>(parsed);
  auto d = selectIndexedSchedule(plans, opts);
  EXPECT_EQ(d.selected.mode, "whole");
  EXPECT_EQ(d.evidence, "partial_calibration");
  EXPECT_FALSE(opts.pipelineTypedH2D);
}

TEST(IndexedSelection, UnusableRatesCannotRejectFeasibleSchedules) {
  auto parsed = costmodel::CostModel::parse(
      "# costmodel calibration v0\nindexed.pinned.t8.producer_gbps 1e-310\n"
      "indexed.pageable.h2d_gbps 2\n");
  TransferOptions opts;
  auto plans = indexedSchedules(wire(122177), opts, 8, 1, {MiB, MiB}, {});
  opts.indexedCalibration = &std::get<costmodel::CostModel>(parsed);
  const auto selected = selectIndexedSchedule(plans, opts);
  EXPECT_EQ(selected.reason, "incumbent_excluded");
  EXPECT_EQ(selected.evidence, "heuristic");
  EXPECT_TRUE(selected.selected.exclusion.empty());
}

TEST(IndexedSchedule, PhysicalRowsTailAndWholeControls) {
  TransferOptions opts;
  opts.chunkSizeOverride = 1;
  auto current = [&](const BoundPlan &w) {
    return indexedSchedules(w, opts, 3, 2, {0, 0}, {}).front();
  };
  auto p = current(wire(7));
  EXPECT_EQ(p.mode, "chunked");
  EXPECT_EQ(p.chunks, 7u);
  EXPECT_EQ(p.buffers, 4u);
  EXPECT_EQ(p.chunkBytes, 200u);
  EXPECT_EQ(p.tailBytes, 200u);
  EXPECT_EQ(p.retainedBytes, 0u);
  EXPECT_EQ(p.peakLiveBytes, 800u);
  EXPECT_EQ(current(wire(1)).mode, "whole");
  opts.chunkSizeOverride = 701;
  auto tail = current(wire(8));
  EXPECT_EQ(tail.chunks, 3u);
  EXPECT_EQ(tail.chunkBytes, 600u);
  EXPECT_EQ(tail.tailBytes, 400u);
  EXPECT_EQ(tail.buffers, 3u);
  EXPECT_EQ(tail.streams, 2u);
  opts.chunkSizeOverride = std::numeric_limits<size_t>::max();
  EXPECT_EQ(current(wire(8)).mode, "whole");
  opts.pipelineTypedH2D = false;
  opts.chunkSizeOverride = 1;
  EXPECT_EQ(current(wire(8)).mode, "whole");
}

TEST(IndexedSchedule, FourMiBSlotsRespectGrowthAndRetainedCapacity) {
  TransferOptions opts;
  opts.nBuffers = 2;
  opts.chunkSizeOverride = 4 * MiB;
  auto current = [&](size_t retained, size_t live) {
    return indexedSchedules(wire(122177), opts, 3, 1, {retained, live}, {})
        .front();
  };
  EXPECT_EQ(current(4 * MiB, 4 * MiB).exclusion, "live_limit");
  EXPECT_EQ(current(8 * MiB, 8 * MiB).exclusion, "live_limit");
  auto grown = current(9 * MiB, 9 * MiB);
  EXPECT_TRUE(grown.exclusion.empty());
  EXPECT_EQ(grown.chunks, 6u);
  EXPECT_EQ(grown.chunkBytes, 4194200u);
  EXPECT_EQ(grown.tailBytes, 3464400u);
  EXPECT_EQ(grown.peakLiveBytes, 9 * MiB);
  EXPECT_EQ(grown.retainedBytes, 9 * MiB);
  // Without retention neither slot grows. Both fit the 8 MiB live quota.
  auto ephemeral = current(0, 8 * MiB);
  EXPECT_TRUE(ephemeral.exclusion.empty());
  EXPECT_EQ(ephemeral.pinnedBytes, 8388400u);
  EXPECT_EQ(ephemeral.retainedBytes, 0u);
}

TEST(IndexedSchedule, LargeRingAndWholeShareTheContextBudget) {
  TransferOptions opts;
  opts.nBuffers = 2;
  opts.chunkSizeOverride = 8 * MiB;
  // The largest of the four GraphSAGE batches has a 25.36 MiB FP16 wire.
  const auto w = wire(132936);
  const auto plans = indexedSchedules(w, opts, 8, 1, {18 * MiB, 18 * MiB}, {});
  const auto &ring = plans.front();
  ASSERT_TRUE(ring.exclusion.empty());
  EXPECT_EQ(ring.chunks, 4u);
  EXPECT_EQ(ring.pinnedBytes, 18 * MiB);
  opts.pipelineTypedH2D = false;
  const std::vector<ScratchBlock> idle = {{9 * MiB, false, true, false},
                                          {9 * MiB, false, true, false}};
  auto whole = [&](size_t budget) {
    return indexedSchedules(w, opts, 8, 1, {budget, budget}, idle).front();
  };
  EXPECT_EQ(whole(18 * MiB).exclusion, "live_limit");
  // At 32 MiB the whole upload evicts both idle slots. At 64 MiB
  // the same upload also leaves the ring available for the next call.
  const size_t capacity = 28 * MiB + 3 * MiB / 4;
  const auto baseline = whole(32 * MiB);
  const auto roomy = whole(64 * MiB);
  EXPECT_TRUE(baseline.exclusion.empty());
  EXPECT_TRUE(roomy.exclusion.empty());
  EXPECT_EQ(baseline.pinnedBytes, capacity);
  EXPECT_EQ(roomy.pinnedBytes, capacity);
  EXPECT_EQ(baseline.retainedBytes, capacity);
  EXPECT_EQ(roomy.retainedBytes, capacity + 18 * MiB);
}

TEST(IndexedSchedule, CannotPartitionAnInterleavedLayout) {
  auto w = wire(20, 30000);
  w.dstStrides = {1, 20};
  TransferOptions opts;
  opts.chunkSizeOverride = 1;
  auto plans = indexedSchedules(w, opts, 4, 1, {MiB, MiB}, {});
  EXPECT_EQ(plans.front().mode, "whole");
  EXPECT_EQ(plans.front().exclusion, "live_limit");
  for (const auto &p : plans)
    if (p.mode != "whole") {
      EXPECT_EQ(p.exclusion, "non_partitionable");
    }
}

TEST(IndexedSchedule, StreamingNeedsWorkersAndWholeWireStorage) {
  TransferOptions opts;
  auto w = wire(1024, 1024);
  auto plans = indexedSchedules(w, opts, 2, 2, {MiB, MiB}, {});
  const auto &p = plans.front();
  EXPECT_EQ(p.mode, "streamed");
  EXPECT_EQ(p.streams, 1u);
  EXPECT_EQ(p.chunks, 8u);
  EXPECT_EQ(p.chunkBytes, MiB / 4);
  EXPECT_EQ(p.exclusion, "live_limit");
  bool fits = false;
  for (const auto &candidate : plans)
    if (candidate.mode == "chunked" && candidate.buffers == 1 &&
        candidate.exclusion.empty())
      fits = true;
  EXPECT_TRUE(fits);
  plans = indexedSchedules(w, opts, 1, 1, {0, 0}, {});
  EXPECT_EQ(plans.front().mode, "whole");
  auto stream = std::find_if(plans.begin(), plans.end(), [](const auto &plan) {
    return plan.mode == "streamed";
  });
  ASSERT_NE(stream, plans.end());
  EXPECT_EQ(stream->exclusion, "workers");
  for (const auto &plan : indexedSchedules(w, opts, 2, 0, {0, 0}, {}))
    EXPECT_EQ(plan.exclusion, "streams");
}

TEST(IndexedSchedule, BusyAndDeviceBlocksAreNeverReused) {
  TransferOptions opts;
  opts.chunkSizeOverride = 600;
  opts.nBuffers = 2;
  opts.pinning = PinningPolicy::Auto;
  opts.minPinnedBytes = 600;
  // Pinned busy block, idle device memory and a larger idle pinned block.
  std::vector<ScratchBlock> blocks = {{600, false, true, true},
                                      {400, true, false, false},
                                      {700, false, true, false}};
  auto plans = indexedSchedules(wire(9), opts, 3, 1, {1400, 1900}, blocks);
  const auto &p = plans.front();
  EXPECT_TRUE(p.exclusion.empty());
  EXPECT_EQ(p.reusedBuffers, 1u);
  EXPECT_EQ(p.pinnedBytes, 700u);
  EXPECT_EQ(p.pageableBytes, 600u);
  EXPECT_EQ(p.peakLiveBytes, 1900u);
  EXPECT_EQ(p.retainedBytes, 1300u);
  EXPECT_FALSE(blocks.back().busy);
  EXPECT_EQ(indexedSchedules(wire(9), opts, 3, 1, {1400, 1899}, blocks)
                .front()
                .exclusion,
            "live_limit");
}

TEST(IndexedSchedule, ProbeDoesNotMaterializeBillionsOfUnselectedChunks) {
  TransferOptions opts;
  constexpr int64_t rows = (int64_t(1) << 34) + 3;
  const auto plans = indexedSchedules(wire(rows), opts, 4, 2, {500, 500}, {});
  auto slot = std::find_if(plans.begin(), plans.end(), [](const auto &p) {
    return p.mode == "chunked" && p.targetBytes == 500 && p.buffers == 1;
  });
  ASSERT_NE(slot, plans.end());
  EXPECT_TRUE(slot->exclusion.empty());
  EXPECT_EQ(slot->chunks, (size_t(1) << 33) + 2);
  EXPECT_EQ(slot->chunkBytes, 400u);
  EXPECT_EQ(slot->tailBytes, 200u);
}

TEST(IndexedSchedule, CheckedCapacityAndPerCallLimit) {
  TransferOptions opts;
  opts.maxScratchBytes = MiB;
  auto p =
      indexedSchedules(wire(1024, 1024), opts, 4, 1, {9 * MiB, 9 * MiB}, {})
          .front();
  EXPECT_EQ(p.mode, "whole");
  EXPECT_EQ(p.exclusion, "live_limit");
  opts.maxScratchBytes = 0;
  std::vector<ScratchBlock> blocks = {
      {std::numeric_limits<size_t>::max() - 99, true, false, true}};
  EXPECT_EQ(
      indexedSchedules(wire(1), opts, 1, 1, {0, 0}, blocks).front().exclusion,
      "overflow");
}
} // namespace
} // namespace reloc::dispatch
