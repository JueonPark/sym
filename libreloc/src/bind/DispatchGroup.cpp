#include "reloc/bind/DispatchGroup.h"
#include "DispatchInternal.h"

namespace reloc::dispatch {

Report group_detail::layoutReport(size_t inputBytes, size_t outputBytes,
                                  TransferDirection direction) {
  Report report;
  report.implementation = "layout_cpu";
  report.policy = "layout";
  report.placementReason = "group_forward_layout";
  report.method = "A";
  report.sourceBytes = inputBytes;
  report.destinationBytes = outputBytes;
  report.wireBytes =
      direction == TransferDirection::HostToDevice ? outputBytes : inputBytes;
  report.artifactVersion = 0;
  return report;
}

namespace {
std::variant<BoundGroup::Step, TransferError> bindStep(GroupMember member) {
  auto src =
      bindTensor(std::move(member.source), OffsetPolicy::Allow, "source");
  if (auto *error = std::get_if<TransferError>(&src))
    return *error;
  auto dst = bindTensor(std::move(member.destination), OffsetPolicy::Allow,
                        "destination");
  if (auto *error = std::get_if<TransferError>(&dst))
    return *error;
  auto &source = std::get<TensorSpec>(src);
  auto &destination = std::get<TensorSpec>(dst);
  if (auto *plan = std::get_if<DispatchTemplate>(&member.plan)) {
    if (plan->direction != member.direction)
      return TransferError{"direction_mismatch",
                           "group direction differs from template"};
    if (!plan->program.pooledTables.empty())
      return TransferError{
          "not_prepared", "borrowed table pointers require a one-shot request"};
    if (auto error = group_detail::checkTyped(*plan, source, destination))
      return *error;
    auto report = group_detail::typedReport(plan->program, member.direction,
                                            plan->selection);
    return BoundGroup::Step{
        BoundGroup::TypedStep{std::move(plan->program),
                              std::move(plan->selection.row)},
        member.direction, std::move(source), std::move(destination),
        std::move(report)};
  }
  auto &plan = std::get<BoundPlan>(member.plan);
  if (auto error = group_detail::checkLayout(plan, source, destination,
                                             member.direction))
    return *error;
  auto report = group_detail::layoutReport(
      source.spanBytes(), destination.spanBytes(), member.direction);
  return BoundGroup::Step{std::move(plan), member.direction, std::move(source),
                          std::move(destination), std::move(report)};
}
} // namespace

std::variant<GroupSpec, TransferError>
bindDispatchGroup(std::vector<GroupMember> members) {
  if (members.empty() || members.size() > 256)
    return TransferError{"invalid_group",
                         "a group must contain between 1 and 256 items"};
  std::shared_ptr<BoundGroup> group(new BoundGroup);
  group->steps_.reserve(members.size());
  for (auto &member : members) {
    auto step = bindStep(std::move(member));
    if (auto *error = std::get_if<TransferError>(&step))
      return *error;
    auto &bound = std::get<BoundGroup::Step>(step);
    const auto &src = bound.source.layout();
    const auto &dst = bound.destination.layout();
    const int device = src.kind == MemoryKind::Cuda   ? src.device
                       : dst.kind == MemoryKind::Cuda ? dst.device
                                                      : -1;
    if (!group->steps_.empty() && group->device_ != device)
      return TransferError{"device_mismatch",
                           "every member must use the group's CUDA device"};
    group->device_ = device;
    if (__builtin_add_overflow(group->outputBytes_,
                               bound.destination.spanBytes(),
                               &group->outputBytes_))
      return TransferError{"integer_overflow", "group output size overflow"};
    group->steps_.push_back(std::move(bound));
  }
  return GroupSpec(std::move(group));
}

} // namespace reloc::dispatch
