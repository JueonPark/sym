#include "reloc/bind/DispatchGroup.h"
#include "DispatchInternal.h"
#include "reloc/TypedValue.h"

namespace reloc::dispatch {

namespace {
using group_detail::isDense;
using typed::Program;

TransferError fail(const char *code, std::string message) {
  return TransferError{code, std::move(message)};
}

// Share program layout checks between one-shot views and bound tensor specs.
template <typename Layout>
std::optional<TransferError>
checkProgramLayout(const Program &program, const Layout &view, size_t span,
                   bool isSource, TransferDirection direction) {
  const char *what = isSource ? "source" : "destination";
  if (direction == TransferDirection::HostToDevice && isSource &&
      view.kind == MemoryKind::Cuda)
    return fail("direction_mismatch",
                "host-to-device source must be host memory");
  if (direction == TransferDirection::DeviceToHost && !isSource &&
      view.kind == MemoryKind::Cuda)
    return fail("direction_mismatch",
                "device-to-host destination must be host memory");
  const uint32_t boundary =
      isSource ? 0 : static_cast<uint32_t>(program.stages.size());
  if (view.elementSize != typed::widthAt(program, boundary))
    return fail("plan_mismatch",
                std::string(what) +
                    " element size differs from the typed "
                    "program's " +
                    std::string(isSource ? "source" : "result") + " type");
  if (!isDense(view))
    return fail("unsupported_layout",
                std::string(what) + " view must be dense row-major");
  if (isSource && !program.pooledTables.empty()) {
    // Pooled programs validated their tables at preparation; the nominal
    // source view only names the first table's allocation.
    if (direction != TransferDirection::HostToDevice ||
        view.kind != MemoryKind::Host)
      return fail("plan_mismatch", "pooled producers upload from the host");
    return std::nullopt;
  }
  if (!program.mask.empty() && (direction != TransferDirection::HostToDevice ||
                                view.extents != program.plan.resultExtents))
    return fail("plan_mismatch",
                "masked fill requires the declared dense H2D shape");
  if (isSource && program.indexedSourceRows) {
    if (direction != TransferDirection::HostToDevice ||
        view.extents != program.indexedSourceExtents)
      return fail("plan_mismatch",
                  "indexed source requires the prepared host row shape");
    return std::nullopt; // the source spans the whole indexed table.
  }
  const int64_t expectedBytes = typed::bytesAt(program, boundary, !isSource);
  if (span != static_cast<size_t>(expectedBytes))
    return fail("plan_mismatch", std::string(what) + " view spans " +
                                     std::to_string(span) +
                                     " bytes but the typed program needs " +
                                     std::to_string(expectedBytes));
  if (isSource) {
    int64_t elements = 1;
    for (int64_t e : view.extents)
      elements *= e;
    if (elements != program.sourceElements)
      return fail("plan_mismatch",
                  "source view element count differs from the program's "
                  "source descriptor");
  }
  return std::nullopt;
}

} // namespace

std::optional<TransferError>
group_detail::checkView(const Program &program, const BufferView &view,
                        bool isSource, TransferDirection direction) {
  auto span = viewSpanBytes(view, isSource ? "source" : "destination");
  if (auto *error = std::get_if<TransferError>(&span))
    return *error;
  return checkProgramLayout(program, view, std::get<size_t>(span), isSource,
                            direction);
}

std::optional<TransferError>
group_detail::checkTyped(const DispatchTemplate &plan, const TensorSpec &source,
                         const TensorSpec &destination) {
  if (auto error = checkProgramLayout(plan.program, source.layout(),
                                      source.spanBytes(), true, plan.direction))
    return error;
  if (auto error =
          checkProgramLayout(plan.program, destination.layout(),
                             destination.spanBytes(), false, plan.direction))
    return error;
  if (plan.cuda != (source.layout().kind == MemoryKind::Cuda ||
                    destination.layout().kind == MemoryKind::Cuda))
    return fail("backend_mismatch",
                "views do not match the prepared device end");
  return std::nullopt;
}

Report group_detail::typedReport(const Program &program,
                                 TransferDirection direction,
                                 const Selection &choice) {
  Report report;
  report.implementation = choice.row.label();
  if (hasTypedId(program))
    report.implementationId = typedId(direction, report.implementation);
  report.policy = choice.policy;
  report.placementReason = choice.reason;
  report.method = choice.row.method;
  report.wireBoundary = choice.row.wireBoundary;
  report.sourceBytes =
      program.indexedSourceRows
          ? program.indexedSourceRows *
                (program.gatherAxis >= 0 ? program.gatherColumns
                                         : program.indexedRowElements) *
                typed::widthAt(program, 0)
          : program.plan.sourceBytes;
  report.wireBytes = choice.row.wireBytes;
  report.destinationBytes = program.plan.destinationBytes;
  report.parameterBytes = program.plan.parameterBytes;
  report.deviceTempBytes = choice.row.deviceTempBytes;
  report.artifactVersion = !program.mask.empty()       ? 4
                           : program.indexedSourceRows ? 2
                                                       : 1;
  const Implementation &row = choice.row;
  const uint32_t stages = static_cast<uint32_t>(program.stages.size());
  if (row.id == kCpuReference)
    report.hostKernel =
        typed::hostKernelName(typed::hostKernel(program, 0, stages));
  else if (row.id == kCpuStagesCudaStages)
    report.hostKernel =
        typed::hostKernelName(typed::hostKernel(program, 0, row.wireBoundary));
  else if (row.id == kCudaStagesThenCpu)
    report.hostKernel = typed::hostKernelName(
        typed::hostKernel(program, row.wireBoundary, stages));
  return report;
}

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
