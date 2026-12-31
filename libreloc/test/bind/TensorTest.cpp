#include "reloc/bind/DispatchGroup.h"
#include "gtest/gtest.h"

#include <limits>

namespace {
using namespace reloc;

TEST(TensorBinding, ProvesStridedSpanWithoutStorage) {
  TensorLayout layout{{2, 3}, {7, 1}, 4};
  auto bound = bindTensor(layout);
  const auto &tensor = std::get<TensorSpec>(bound);
  EXPECT_EQ(tensor.spanBytes(), 40u);
  layout.strides[0] = 2;
  EXPECT_EQ(tensor.layout().strides[0], 7);
  EXPECT_EQ(std::get<TransferError>(bindTensor(layout)).code,
            "unsupported_layout");
  layout.strides[0] = std::numeric_limits<int64_t>::max();
  EXPECT_EQ(std::get<TransferError>(bindTensor(layout)).code,
            "integer_overflow");
  layout = {{2}, {1}, 4, MemoryKind::Cuda, -1};
  EXPECT_EQ(std::get<TransferError>(bindTensor(layout)).code, "invalid_view");
}

TEST(TensorBinding, ResolvesLayoutAndChecksAllMembersAtRegistration) {
  BoundPlan plan;
  plan.extents = {2, 3};
  plan.srcStrides = {7, 1};
  plan.dstStrides = {3, 1};
  plan.elementSize = 4;
  plan.totalBytes = 24;
  dispatch::GroupMember member{plan, {{2, 3}, {7, 1}, 4}, {{2, 3}, {3, 1}, 4}};
  auto result = dispatch::bindDispatchGroup({member, member});
  const auto &spec = std::get<dispatch::GroupSpec>(result);
  ASSERT_EQ(spec->size(), 2u);
  EXPECT_EQ((*spec)[0].source.spanBytes(), 40u);
  EXPECT_EQ((*spec)[1].destination.spanBytes(), 24u);
  EXPECT_EQ(spec->outputBytes(), 48u);
  auto bad = member;
  bad.destination.strides = {1, 2};
  EXPECT_EQ(
      std::get<TransferError>(dispatch::bindDispatchGroup({member, bad})).code,
      "unsupported_layout");
  bad = member;
  bad.source.strides = {3, 1};
  EXPECT_EQ(
      std::get<TransferError>(dispatch::bindDispatchGroup({member, bad})).code,
      "plan_mismatch");
  bad = member;
  bad.destination.kind = MemoryKind::Cuda;
  bad.destination.device = 0;
  EXPECT_EQ(
      std::get<TransferError>(dispatch::bindDispatchGroup({member, bad})).code,
      "device_mismatch");
}

TEST(TensorBinding, RejectsBorrowedProducerStorage) {
  dispatch::DispatchTemplate plan;
  plan.program.pooledTables.emplace_back();
  dispatch::GroupMember member{plan, {{2}, {1}, 4}, {{2}, {1}, 4}};
  EXPECT_EQ(std::get<TransferError>(dispatch::bindDispatchGroup({member})).code,
            "not_prepared");
}
} // namespace
