#include "reloc/runtime/DispatchGroup.h"

namespace reloc::dispatch {
namespace {

std::optional<TransferError>
validate(const GroupSpec &spec, const std::vector<GroupBinding> &bindings) {
  if (!spec)
    return TransferError{"not_prepared",
                         "group has no reusable binding structure"};
  if (bindings.size() != spec->size())
    return TransferError{"invalid_group",
                         "binding count differs from prepared group"};
  StorageChecks checks(2 * bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &step = (*spec)[i];
    if (auto error = checks.input(step.source, bindings[i].source))
      return error;
    if (auto error = checks.output(step.destination, bindings[i].destination))
      return error;
  }
  return std::nullopt;
}

void setStorage(BufferView &view, StorageBinding live) {
  view.base = live.base;
  view.capacityBytes = live.capacityBytes;
  view.offsetBytes = live.offsetBytes;
}

BufferView makeView(const TensorSpec &spec, StorageBinding live) {
  const auto &layout = spec.layout();
  return {live.base,      live.capacityBytes, live.offsetBytes, layout.extents,
          layout.strides, layout.elementSize, layout.kind,      layout.device};
}

} // namespace

std::variant<GroupRequest, TransferError>
makeDispatchSlot(GroupSpec spec, const std::vector<GroupBinding> &bindings) {
  if (auto error = validate(spec, bindings))
    return *error;
  GroupRequest group;
  group.spec = std::move(spec);
  group.device = group.spec->device();
  group.report.outputBytes = group.spec->outputBytes();
  group.items.reserve(bindings.size());
  group.reports.reserve(bindings.size());
  // Materialize the existing executor's request objects just once per slot.
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &step = (*group.spec)[i];
    auto src = makeView(step.source, bindings[i].source);
    auto dst = makeView(step.destination, bindings[i].destination);
    if (const auto *typed =
            std::get_if<BoundGroup::TypedStep>(&step.operation)) {
      group.items.emplace_back(
          DispatchRequest{typed->program, std::move(src), std::move(dst),
                          step.direction, typed->selected, step.initialReport});
    } else {
      group.items.emplace_back(TransferRequest{
          std::get<BoundPlan>(step.operation), std::move(src), std::move(dst),
          step.direction, step.source.spanBytes(),
          step.destination.spanBytes()});
    }
    group.reports.push_back(step.initialReport);
  }
  return group;
}

std::optional<TransferError>
rebindDispatchGroup(GroupRequest &group,
                    const std::vector<GroupBinding> &bindings) {
  if (group.executing || group.pending->load())
    return TransferError{"group_pending", "cannot rebind a pending group"};
  if (group.failed)
    return TransferError{"group_failed", "a failed group cannot be rebound"};
  if (!group.spec || group.spec->size() != group.items.size() ||
      group.items.size() != group.reports.size())
    return TransferError{"not_prepared",
                         "group has no reusable binding structure"};
  if (auto error = validate(group.spec, bindings))
    return error;

  // No slot changes until the last operand has passed all cross-member checks.
  group.report = {};
  group.report.outputBytes = group.spec->outputBytes();
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &initial = (*group.spec)[i].initialReport;
    std::visit(
        [&](auto &request) {
          setStorage(request.source, bindings[i].source);
          setStorage(request.destination, bindings[i].destination);
          request.consumed = false;
        },
        group.items[i]);
    if (auto *typed = std::get_if<DispatchRequest>(&group.items[i]))
      typed->report = initial;
    group.reports[i] = initial;
  }
  group.consumed = false;
  ++group.rebindCount;
  return std::nullopt;
}

std::variant<GroupRequest, TransferError>
prepareReusableDispatchGroup(const std::vector<GroupEntry> &entries) {
  if (entries.empty() || entries.size() > 256)
    return TransferError{"invalid_group",
                         "a group must contain between 1 and 256 items"};
  auto layout = [](const BufferView &v) -> TensorLayout {
    return {v.extents, v.strides, v.elementSize, v.kind, v.device};
  };
  auto storage = [](const BufferView &v) -> StorageBinding {
    return {v.base, v.capacityBytes, v.offsetBytes};
  };
  std::vector<GroupMember> members;
  std::vector<GroupBinding> bindings;
  members.reserve(entries.size());
  bindings.reserve(entries.size());
  for (const auto &entry : entries) {
    members.push_back({entry.plan, layout(entry.source),
                       layout(entry.destination), entry.direction});
    bindings.push_back({storage(entry.source), storage(entry.destination)});
  }
  auto spec = bindDispatchGroup(std::move(members));
  if (auto *error = std::get_if<TransferError>(&spec))
    return *error;
  return makeDispatchSlot(std::get<GroupSpec>(std::move(spec)), bindings);
}

} // namespace reloc::dispatch
