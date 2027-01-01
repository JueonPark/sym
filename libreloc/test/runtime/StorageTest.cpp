#include "reloc/HostBackend.h"
#include "reloc/runtime/DispatchGroup.h"
#include "gtest/gtest.h"

#include <array>
#include <limits>

namespace {
using namespace reloc;
using namespace reloc::dispatch;

TEST(LiveStorage, ManySourcesAndOneCompactOutput) {
  TensorLayout host{{4}, {1}, 4};
  auto compact = std::get<TensorSpec>(bindTensor(host, OffsetPolicy::Zero));
  auto general = std::get<TensorSpec>(bindTensor(host));
  StorageChecks checks(3);
  ASSERT_FALSE(checks.input(compact, {100, 16, 0}));
  ASSERT_FALSE(checks.input(compact, {100, 16, 0})); // shared reads
  EXPECT_EQ(checks.output(compact, {200, 20, 4})->code, "invalid_view");
  EXPECT_EQ(checks.output(general, {110, 20, 4})->code, "group_alias");
  EXPECT_EQ(checks.output(general, {200, 19, 4})->code,
            "insufficient_capacity");
  EXPECT_EQ(
      checks
          .output(general, {std::numeric_limits<uintptr_t>::max() - 8, 16, 0})
          ->code,
      "integer_overflow");
  ASSERT_FALSE(checks.output(general, {112, 20, 4})); // adjacent
  EXPECT_EQ(checks.input(compact, {117, 16, 0})->code, "group_alias");
  host.kind = MemoryKind::Cuda;
  host.device = 0;
  auto cuda = std::get<TensorSpec>(bindTensor(host));
  EXPECT_FALSE(checks.output(cuda, {116, 16, 0}));
}

TEST(LiveStorage, SharedStepsIndependentSlotsAndAtomicRetry) {
  BoundPlan plan;
  plan.extents = {4};
  plan.srcStrides = plan.dstStrides = {1};
  plan.perm = {0};
  plan.elementSize = 4;
  plan.totalBytes = 16;
  plan.L = 4;
  TensorLayout layout{{4}, {1}, 4};
  GroupMember member{plan, layout, layout};
  auto spec = std::get<GroupSpec>(bindDispatchGroup({member, member}));
  using Data = std::array<int, 4>;
  Data a{1, 2, 3, 4}, b{5, 6, 7, 8}, x{}, y{}, u{}, v{};
  auto storage = [](Data &data) -> BufferBinding {
    return {reinterpret_cast<uintptr_t>(data.data()), sizeof(data), 0};
  };
  std::vector<GroupBinding> first{{storage(a), storage(x)},
                                  {storage(b), storage(y)}};
  std::vector<GroupBinding> next{{storage(b), storage(u)},
                                 {storage(a), storage(v)}};
  auto left = std::get<GroupRequest>(makeDispatchSlot(spec, first));
  auto right = std::get<GroupRequest>(makeDispatchSlot(spec, next));
  EXPECT_EQ(left.spec, right.spec);
  EXPECT_NE(left.pending, right.pending);
  left.pending->store(true);
  EXPECT_EQ(rebindDispatchGroup(left, next)->code, "group_pending");
  EXPECT_FALSE(rebindDispatchGroup(right, next));
  left.pending->store(false);
  right.failed = true;
  EXPECT_EQ(rebindDispatchGroup(right, first)->code, "group_failed");

  next[1].destination.capacityBytes = 15;
  EXPECT_EQ(std::get<TransferError>(makeDispatchSlot(spec, next)).code,
            "insufficient_capacity");
  EXPECT_EQ(rebindDispatchGroup(left, next)->code, "insufficient_capacity");
  next[1].destination = storage(u);
  EXPECT_EQ(rebindDispatchGroup(left, next)->code, "group_alias");
  EXPECT_EQ(left.rebindCount, 0u);
  // Execute the old slot, including its first operand, after both failures.
  HostBackend backend;
  for (auto &item : left.items)
    ASSERT_FALSE(executeTransfer(std::get<TransferRequest>(item), backend, {}));
  EXPECT_EQ(x, a);
  EXPECT_EQ(y, b);
  EXPECT_EQ(u, Data{});
}
} // namespace
