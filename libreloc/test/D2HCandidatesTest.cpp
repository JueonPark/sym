#include "reloc/D2HCandidates.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <limits>
#include <set>
#include <variant>
#include <vector>

namespace {
using namespace reloc;
using namespace reloc::costmodel;

// One dense extent, scale 127 and an original CPU-first download.
auto decode(int64_t n) {
  std::vector<uint8_t> bytes = {'R', 'P', 'L', 'N'};
  for (uint32_t word : {5, 0, 127, 0, 1, 0, 1, 2, 3, 4, 5})
    for (unsigned shift = 0; shift < 32; shift += 8)
      bytes.push_back(word >> shift);
  for (unsigned shift = 0; shift < 64; shift += 8)
    bytes.push_back(static_cast<uint64_t>(n) >> shift);
  return decodeD2HPlan(bytes.data(), bytes.size());
}

TEST(D2HCandidates, AllRowsCarryOrderedPassesAndLiveStorage) {
  auto decoded = decode(34);
  const auto &plan = std::get<D2HPlan>(decoded);
  D2HPolicy policy;
  policy.maxDeviceBytes = 170;
  policy.maxPinnedBytes = 136;
  D2HCapabilities target;
  target.triton = true;
  auto rows = describeD2H(plan, target, policy);
  ASSERT_EQ(rows.size(), 14u);
  std::set<std::string> ids;
  for (const auto &row : rows) {
    const auto &impl = std::get<dispatch::Implementation>(row.availability);
    EXPECT_TRUE(ids.insert(impl.label()).second);
    EXPECT_EQ(impl.wireBoundary, row.cut);
    EXPECT_EQ(impl.deviceTempBytes, static_cast<int64_t>(row.deviceBytes));
    EXPECT_EQ(impl.wireBytes, static_cast<int64_t>(row.wireBytes));
    EXPECT_EQ(row.pinnedBytes, row.pinned ? row.wireBytes : 0);
    ASSERT_FALSE(row.buffers.empty());
    EXPECT_EQ(row.buffers.front().type, D2HType::FP16);
    EXPECT_EQ(row.buffers.front().memory, D2HMemory::Device);
    EXPECT_EQ(row.buffers.back().type, D2HType::UInt8);
    EXPECT_EQ(row.buffers.back().memory, D2HMemory::Pageable);
    unsigned stage = 0, input = 0, downloads = 0;
    for (unsigned i = 0; i < row.passes.size(); ++i) {
      const auto &pass = row.passes[i];
      EXPECT_EQ(pass.input, input);
      EXPECT_EQ(pass.begin, stage);
      if (pass.kind == D2HPassKind::Download) {
        ++downloads;
        EXPECT_EQ(stage, row.cut);
        EXPECT_EQ(pass.end, stage);
      }
      for (auto index : {pass.input, pass.output}) {
        ASSERT_LT(index, row.buffers.size());
        EXPECT_LE(row.buffers[index].firstUse, i);
        EXPECT_GE(row.buffers[index].lastUse, i);
      }
      input = pass.output;
      stage = pass.end;
    }
    EXPECT_EQ(downloads, 1u);
    EXPECT_EQ(stage, 5u);
    EXPECT_EQ(input, row.buffers.size() - 1);
  }
  const auto &torch = rows[10];
  EXPECT_EQ(torch.passes.size(), 6u);
  EXPECT_EQ(torch.buffers.size(), 4u);
  EXPECT_EQ(torch.buffers[1].lastUse, 4u);
  EXPECT_EQ(torch.buffers[2].firstUse, 4u);
  const auto &fused = rows[13];
  ASSERT_EQ(fused.passes.size(), 3u);
  EXPECT_EQ(fused.passes.front().end, 5u);
  EXPECT_EQ(fused.buffers[2].memory, D2HMemory::Pinned);
  EXPECT_EQ(fused.passes.back().kind, D2HPassKind::HostCopy);
}

TEST(D2HCandidates, HardExclusionsSurviveForceAndChangesInCapability) {
  auto decoded = decode(34);
  const auto &plan = std::get<D2HPlan>(decoded);
  D2HPolicy policy;
  policy.maxDeviceBytes = 34;
  policy.forceCut = 5;
  D2HCapabilities target;
  auto rows = describeD2H(plan, target, policy);
  for (const auto &row : rows)
    EXPECT_TRUE(std::holds_alternative<dispatch::Exclusion>(row.availability));
  EXPECT_EQ(std::get<dispatch::Exclusion>(rows[12].availability).reason,
            "triton_unavailable");
  target.triton = true;
  auto enabled = describeD2H(plan, target, policy);
  EXPECT_EQ(std::get<dispatch::Exclusion>(rows[12].availability).id,
            std::get<dispatch::Implementation>(enabled[12].availability).id);
  target.pinned = false;
  policy.maxPinnedBytes = 34;
  policy.pinning = PinningPolicy::Pinned;
  auto noPin = describeD2H(plan, target, policy);
  EXPECT_EQ(std::get<dispatch::Exclusion>(noPin[13].availability).reason,
            "pinning_unavailable");
}

TEST(D2HCandidates, RowsRetainTheVerifiedPlanAfterDecoding) {
  auto rows = describeD2H(std::get<D2HPlan>(decode(34)), {}, {});
  for (const auto &row : rows) {
    ASSERT_NE(row.plan, nullptr);
    EXPECT_EQ(row.plan->shape, std::vector<int64_t>{34});
    EXPECT_EQ(row.plan->scale, 127u);
    EXPECT_EQ(row.plan->originalCut, 0u);
    EXPECT_EQ(row.wireBytes,
              row.plan->elements * static_cast<uint8_t>(row.wireType));
  }
}

TEST(D2HCandidates, FootprintLimitsAreCheckedPerRow) {
  constexpr auto n = std::numeric_limits<int64_t>::max() / 4;
  EXPECT_TRUE(std::holds_alternative<DecodeError>(decode(n + 1)));
  auto decoded = decode(n);
  D2HPolicy policy;
  policy.maxDeviceBytes = std::numeric_limits<uint64_t>::max();
  auto rows = describeD2H(std::get<D2HPlan>(decoded), {}, policy);
  EXPECT_EQ(std::get<dispatch::Implementation>(rows[8].availability).wireBytes,
            4 * n);
  EXPECT_EQ(rows[10].deviceBytes, 5ULL * n);
  EXPECT_EQ(std::get<dispatch::Exclusion>(rows[10].availability).reason,
            "device_size_overflow");
}
} // namespace
