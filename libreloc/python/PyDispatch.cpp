//===- PyDispatch.cpp - typed dispatch bindings (R3, issue #147) ----------===//

#include "PyDispatch.h"
#include "PyCostEvaluator.h"
#include "PyPinning.h"

#include "reloc/CostEvaluator.h"
#include "reloc/Dispatch.h"
#include "reloc/DispatchResources.h"
#include "reloc/GatherPool.h"
#include "reloc/HostBackend.h"
#ifdef RELOC_ENABLE_CUDA
#include "reloc/CudaBackend.h"
#endif

#include <pybind11/stl.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace {

/// pyreloc.TransferError is registered by PyTransfer.cpp; raising the same
/// Python type from here keeps one exception for every request-level
/// failure ("<code>: <detail>").
[[noreturn]] void raise(const reloc::TransferError &error) {
  py::object module = py::module_::import("pyreloc._pyreloc");
  py::object type = module.attr("TransferError");
  PyErr_SetString(reinterpret_cast<PyObject *>(type.ptr()),
                  (error.code + ": " + error.message).c_str());
  throw py::error_already_set();
}

reloc::TransferDirection parseDirection(const std::string &direction) {
  if (direction == "h2d")
    return reloc::TransferDirection::HostToDevice;
  if (direction == "d2h")
    return reloc::TransferDirection::DeviceToHost;
  throw py::value_error("direction must be 'h2d' or 'd2h', got '" + direction +
                        "'");
}

const char *directionName(reloc::TransferDirection direction) {
  return direction == reloc::TransferDirection::HostToDevice ? "h2d" : "d2h";
}

reloc::dispatch::Policy parsePolicy(const std::string &policy) {
  if (policy == "auto")
    return reloc::dispatch::Policy::Auto;
  if (policy == "original_cpu")
    return reloc::dispatch::Policy::OriginalCpu;
  throw py::value_error("policy must be 'auto' or 'original_cpu', got '" +
                        policy + "'");
}

py::dict rowDict(const reloc::dispatch::Implementation &row,
                 std::optional<reloc::TransferDirection> direction) {
  py::dict out;
  out["implementation"] = row.label();
  if (direction)
    out["id"] = reloc::dispatch::typedId(*direction, row.label());
  out["wire_boundary"] = row.wireBoundary;
  out["wire_result_layout"] = row.wireResultLayout;
  out["wire_bytes"] = row.wireBytes;
  out["device_temp_bytes"] = row.deviceTempBytes;
  out["method"] = row.method;
  return out;
}

py::dict scheduleDict(const reloc::dispatch::IndexedSchedule &p) {
  return py::dict(
      py::arg("mode") = p.mode, py::arg("exclusion") = p.exclusion,
      py::arg("target_bytes") = p.targetBytes, py::arg("chunks") = p.chunks,
      py::arg("chunk_bytes") = p.chunkBytes,
      py::arg("tail_bytes") = p.tailBytes, py::arg("buffers") = p.buffers,
      py::arg("streams") = p.streams, py::arg("threads") = p.threads,
      py::arg("pinned_bytes") = p.pinnedBytes,
      py::arg("pageable_bytes") = p.pageableBytes,
      py::arg("reused_buffers") = p.reusedBuffers,
      py::arg("peak_live_bytes") = p.peakLiveBytes,
      py::arg("retained_bytes") = p.retainedBytes);
}

py::dict reportDict(const reloc::dispatch::Report &r) {
  py::dict out;
  out["implementation"] = r.implementation;
  if (!r.implementationId.empty())
    out["id"] = r.implementationId;
  out["policy"] = r.policy;
  out["placement_reason"] = r.placementReason;
  out["method"] = r.method;
  out["wire_boundary"] = r.wireBoundary;
  out["source_bytes"] = r.sourceBytes;
  out["wire_bytes"] = r.wireBytes;
  out["destination_bytes"] = r.destinationBytes;
  out["parameter_bytes"] = r.parameterBytes;
  out["payload_bytes_transferred"] = r.payloadBytesTransferred;
  out["device_temp_bytes"] = r.deviceTempBytes;
  out["artifact_version"] = r.artifactVersion;
  out["executed"] = r.executed;
  out["host_pipeline"] = r.hostPipeline;
  out["host_kernel"] = r.hostKernel;
  out["host_chunks"] = r.hostChunks;
  out["host_chunk_bytes"] = r.hostChunkBytes;
  out["host_buffers"] = r.hostBuffers;
  if (r.indexedDecision) {
    const auto &d = *r.indexedDecision;
    py::dict decision;
    decision["selected"] = scheduleDict(d.selected);
    decision["reason"] = d.reason;
    decision["evidence"] = d.evidence;
    decision["decision_ns"] = d.decisionNs;
    decision["producer_us"] = d.producerUs;
    decision["submit_us"] = d.submitUs;
    decision["copy_us"] = d.copyUs;
    decision["estimate_us"] = d.estimateUs;
    decision["actual_copies"] = d.actualCopies;
    decision["peak_live_bytes"] = d.peakLiveBytes;
    decision["retained_bytes"] = d.retainedBytes;
    decision["peak_live_pinned_bytes"] = d.peakPinnedBytes;
    decision["retained_pinned_bytes"] = d.retainedPinnedBytes;
    decision["host_pipeline"] = r.hostPipeline;
    decision["host_chunks"] = r.hostChunks;
    decision["host_chunk_bytes"] = r.hostChunkBytes;
    decision["host_buffers"] = r.hostBuffers;
    out["indexed_decision"] = std::move(decision);
  }
  if (!r.indexedSchedules.empty()) {
    py::list plans;
    for (const auto &p : r.indexedSchedules)
      plans.append(scheduleDict(p));
    out["indexed_schedules"] = std::move(plans);
  }
  out["staging"] = stagingReport(r.staging);
  return out;
}

reloc::typed::Program checkedProgram(const reloc::TypedBoundPlan &bound) {
  auto prepared = reloc::typed::prepareProgram(bound);
  if (auto *error = std::get_if<reloc::typed::ExecutionError>(&prepared))
    raise({error->code, error->message});
  return std::get<reloc::typed::Program>(std::move(prepared));
}
const reloc::typed::Program &
checkedProgram(const reloc::typed::Program &program) {
  return program;
}

py::dict capabilityDict(const reloc::dispatch::Capability &capability,
                        std::optional<reloc::TransferDirection> direction) {
  py::list eligible, excluded;
  for (const auto &row : capability.eligible)
    eligible.append(rowDict(row, direction));
  for (const auto &row : capability.excluded) {
    py::dict entry;
    entry["implementation"] = row.id;
    if (direction)
      entry["id"] = reloc::dispatch::typedId(*direction, row.id);
    entry["reason"] = row.reason;
    excluded.append(entry);
  }
  py::dict out;
  out["eligible"] = eligible;
  out["excluded"] = excluded;
  return out;
}

template <typename Plan>
py::dict queryCapability(const Plan &bound, const std::string &direction,
                         const std::string &device) {
  if (device != "host" && device != "cuda")
    throw py::value_error("device must be 'host' or 'cuda', got '" + device +
                          "'");
  const auto &program = checkedProgram(bound);
  auto dir = parseDirection(direction);
  auto capability =
      reloc::dispatch::queryCapability(program, dir, device == "cuda");
  return capabilityDict(capability, reloc::dispatch::hasTypedId(program)
                                        ? std::optional{dir}
                                        : std::nullopt);
}

template <typename Plan>
reloc::dispatch::DispatchRequest
prepareDispatch(const Plan &bound, const reloc::BufferView &source,
                const reloc::BufferView &destination,
                const std::string &direction, const std::string &policy,
                const reloc::costmodel::CostModel *calibration, int threads,
                const std::string &implementation,
                const reloc::costmodel::TypedCosts *completed) {
  if (threads < 1)
    throw py::value_error("threads must be >= 1");
  reloc::dispatch::Options options;
  options.policy = parsePolicy(policy);
  options.model = calibration;
  options.threads = threads;
  options.cuda = source.kind == reloc::MemoryKind::Cuda ||
                 destination.kind == reloc::MemoryKind::Cuda;
  options.implementation = implementation;
  options.completed = completed;
  auto prepared = reloc::dispatch::prepareDispatch(
      bound, source, destination, parseDirection(direction), options);
  if (auto *error = std::get_if<reloc::TransferError>(&prepared))
    raise(*error);
  return std::get<reloc::dispatch::DispatchRequest>(std::move(prepared));
}

py::dict executeDispatchPy(
    reloc::dispatch::DispatchRequest &request, const py::object &callerStream,
    int nBuffers, int nStreams, int gatherThreads,
    std::shared_ptr<reloc::GatherPool> pool, const std::string &pinning,
    std::optional<size_t> minPinnedBytes, bool directDenseUpload, bool pipeline,
    size_t chunkSize, std::shared_ptr<reloc::dispatch::Resources> resources,
    const py::object &owners, bool reportIndexedSchedules, bool autoIndexedH2D,
    const reloc::costmodel::CostModel *indexedCalibration) {
  if (request.executing)
    raise({"already_executed", "typed request is executing"});
  request.executing = true;
  struct Reset {
    bool &value;
    ~Reset() { value = false; }
  } reset{request.executing};
  std::shared_ptr<py::object> token;
  if (resources || !owners.is_none()) {
    if (!py::isinstance<py::tuple>(owners) || py::len(owners) != 2 ||
        owners[py::int_(0)].is_none() || owners[py::int_(1)].is_none())
      throw py::value_error("owners must strongly own source and destination");
    token = std::make_shared<py::object>(owners);
  }
  if (nBuffers < 1)
    throw py::value_error("n_buffers must be >= 1");
  if (nStreams < 1)
    throw py::value_error("n_streams must be >= 1");
  if (gatherThreads < 0)
    throw py::value_error("gather_threads must be >= 0 (0 = all cores)");
  if (pool && pool->closed())
    throw py::value_error("gather_pool is closed");
  reloc::TransferOptions options;
  options.nBuffers = nBuffers;
  options.pinning = parsePinning(pinning);
  options.minPinnedBytes = minPinnedBytes;
  request.report.staging.clear();
  options.staging = &request.report.staging;
  options.directDenseUpload = directDenseUpload;
  options.pipelineTypedH2D = pipeline;
  options.reportIndexedSchedules = reportIndexedSchedules;
  if (indexedCalibration && !autoIndexedH2D)
    throw py::value_error("indexed_calibration requires auto_indexed_h2d");
  options.autoIndexedH2D = autoIndexedH2D;
  options.indexedCalibration = indexedCalibration;
  options.chunkSizeOverride = chunkSize;
  options.gatherThreads = static_cast<unsigned>(gatherThreads);
  options.gather = pool.get();
  if (!callerStream.is_none()) {
    options.hasCallerStream = true;
    options.callerStream =
        reinterpret_cast<const void *>(callerStream.cast<uintptr_t>());
  }
  const bool cuda = request.source.kind == reloc::MemoryKind::Cuda ||
                    request.destination.kind == reloc::MemoryKind::Cuda;
  const int device = request.source.kind == reloc::MemoryKind::Cuda
                         ? request.source.device
                         : request.destination.device;
  if ((reportIndexedSchedules || autoIndexedH2D) &&
      (!cuda || !token || !directDenseUpload ||
       !request.program.indexedSourceRows ||
       request.direction != reloc::TransferDirection::HostToDevice))
    throw py::value_error("scheduling needs an owned indexed CUDA "
                          "upload with direct_dense_upload");
  std::optional<reloc::TransferError> error;
  {
    // The Python caller retains every owner (tensors, parameters, request)
    // for the duration of this blocking call; only the GIL is released.
    py::gil_scoped_release release;
    if (cuda) {
#ifdef RELOC_ENABLE_CUDA
      if (resources) {
        error =
            resources->execute(request, device, nStreams, options, token).error;
      } else if (token) {
        reloc::dispatch::Resources ephemeral(0);
        error =
            ephemeral.execute(request, device, nStreams, options, token).error;
      } else {
        // Raw callers retain their buffers and backend lifetimes themselves.
        reloc::CudaBackend backend(
            nStreams, device,
            reloc::usePinnedStaging(options, request.selected.wireBytes,
                                    false));
        error = reloc::dispatch::executeDispatch(request, backend, options);
      }
#else
      (void)device;
      error = reloc::TransferError{
          "backend_failure", "pyreloc was built without RELOC_ENABLE_CUDA"};
#endif
    } else {
      reloc::HostBackend backend(nStreams);
      error = reloc::dispatch::executeDispatch(request, backend, options);
    }
  }
  if (error)
    raise(*error);
  return reportDict(request.report);
}

py::dict groupReport(size_t count, const reloc::dispatch::GroupReport &r,
                     const std::vector<reloc::dispatch::Report> &reports) {
  py::dict out;
  out["logical_transfers"] = count;
  out["request_count"] = 1;
  out["completion_granularity"] = "group";
  out["payload_copy_calls"] = r.payloadCopyCalls;
  out["parameter_uploads"] = r.parameterUploads;
  out["parameter_reuses"] = r.parameterReuses;
  out["parameter_upload_bytes"] = r.parameterUploadBytes;
  out["packing_bytes"] = r.packingBytes;
  out["host_transform_bytes"] = r.hostTransformBytes;
  out["kernel_launches"] = r.kernelLaunches;
  out["output_bytes"] = r.outputBytes;
  out["copy_calls"] = r.copyCalls;
  out["event_records"] = r.eventRecords;
  out["event_waits"] = r.eventWaits;
  out["caller_waits"] = r.callerWaits;
  out["scratch_peak_bytes"] = r.scratchPeakBytes;
  out["staging"] = stagingReport(r.staging);
  py::list items;
  for (const auto &item : reports)
    items.append(reportDict(item));
  out["items"] = items;
  return out;
}
py::dict groupReport(const reloc::dispatch::GroupRequest &group) {
  return groupReport(group.items.size(), group.report, group.reports);
}

struct GroupCounterState {
  uint64_t groups = 0, transfers = 0, payload = 0, materializations = 0;
  std::map<std::string, uint64_t> dispatches;
};
struct GroupReportSnapshot {
  reloc::dispatch::GroupReport group;
  std::vector<reloc::dispatch::Report> items;
  std::shared_ptr<GroupCounterState> counters;
  py::dict report() const {
    auto result = groupReport(items.size(), group, items);
    ++counters->materializations;
    return result;
  }
};
struct GroupCounters {
  std::shared_ptr<GroupCounterState> state =
      std::make_shared<GroupCounterState>();
  GroupReportSnapshot capture(const reloc::dispatch::GroupRequest &group) {
    if (group.executing || group.pending->load() || !group.consumed ||
        group.failed)
      throw py::value_error(
          "accounting requires successful completed group work");
    GroupReportSnapshot snapshot{group.report, group.reports, state};
    for (const auto &item : snapshot.items)
      if (!item.executed)
        throw py::value_error("accounting requires completed group items");
    ++state->groups;
    state->transfers += snapshot.items.size();
    for (const auto &item : snapshot.items) {
      state->payload += item.payloadBytesTransferred;
      ++state->dispatches[item.implementation];
    }
    return snapshot;
  }
  py::dict stats() const {
    py::dict result;
    result["groups"] = state->groups;
    result["logical_transfers"] = state->transfers;
    result["payload_bytes"] = state->payload;
    result["dispatches"] = py::cast(state->dispatches);
    result["report_materializations"] = state->materializations;
    return result;
  }
};

void rebindGroup(
    reloc::dispatch::GroupRequest &group,
    const std::vector<std::tuple<uintptr_t, size_t, size_t, uintptr_t, size_t,
                                 size_t>> &args) {
  std::vector<reloc::dispatch::GroupBinding> bindings;
  bindings.reserve(args.size());
  for (const auto &[src, srcSize, srcOffset, dst, dstSize, dstOffset] : args)
    bindings.push_back({{src, srcSize, srcOffset}, {dst, dstSize, dstOffset}});
  if (auto error = reloc::dispatch::rebindDispatchGroup(group, bindings))
    raise(*error);
}
using GroupArguments = std::tuple<
    std::variant<reloc::dispatch::DispatchTemplate, reloc::BoundPlan>,
    reloc::BufferView, reloc::BufferView, std::string>;
reloc::dispatch::GroupRequest
prepareGroup(const std::vector<GroupArguments> &args) {
  std::vector<reloc::dispatch::GroupEntry> entries;
  entries.reserve(args.size());
  for (const auto &[plan, source, destination, direction] : args)
    entries.push_back({plan, source, destination, parseDirection(direction)});
  auto group = reloc::dispatch::prepareDispatchGroup(entries);
  if (auto *error = std::get_if<reloc::TransferError>(&group))
    raise(*error);
  return std::get<reloc::dispatch::GroupRequest>(std::move(group));
}
template <bool Async>
py::object executeGroupPy(reloc::dispatch::GroupRequest &group,
                          const py::object &callerStream, int gatherThreads,
                          std::shared_ptr<reloc::GatherPool> pool,
                          const std::string &pinning,
                          std::optional<size_t> minPinnedBytes,
                          size_t maxScratchBytes,
                          std::shared_ptr<reloc::dispatch::Resources> resources,
                          const py::object &owners, bool deviceLayout,
                          int nBuffers, bool chunkedMembers) {
  if (group.executing || group.consumed || group.failed)
    raise({"already_executed", "group is executing or already executed"});
  if (!py::isinstance<py::tuple>(owners) ||
      (py::len(owners) != 2 && py::len(owners) != 3))
    throw py::value_error("owners must be (source owners, destination owners"
                          "[, extra owners])");
  for (size_t part = 0; part < py::len(owners); ++part) {
    const py::object members = owners[py::int_(part)];
    if (!py::isinstance<py::tuple>(members) ||
        (part < 2 && py::len(members) != group.items.size()))
      throw py::value_error("each group buffer needs a strong owner");
    for (const auto &owner : members.cast<py::tuple>())
      if (owner.is_none())
        throw py::value_error("group owner cannot be None");
  }
  if (gatherThreads < 1 || !maxScratchBytes)
    throw py::value_error(
        "gather_threads and max_scratch_bytes must be positive");
  if (pool && pool->closed())
    throw py::value_error("gather_pool is closed");
  if (nBuffers < 1)
    throw py::value_error("n_buffers must be >= 1");
  reloc::TransferOptions options;
  options.nBuffers = nBuffers;
  options.gatherThreads = gatherThreads;
  options.gather = pool.get();
  options.pinning = parsePinning(pinning);
  options.minPinnedBytes = minPinnedBytes;
  options.maxScratchBytes = maxScratchBytes;
  options.staging = &group.report.staging;
  options.deviceLayout = deviceLayout;
  options.chunkedGroupMembers = chunkedMembers;
  if (!callerStream.is_none()) {
    options.hasCallerStream = true;
    options.callerStream =
        reinterpret_cast<const void *>(callerStream.cast<uintptr_t>());
  }
  // Async handles retain the native request and borrowed pool too. The final
  // owner can be released by a native destructor, so acquire the GIL there.
  auto token = std::shared_ptr<py::object>(
      new py::object(py::make_tuple(
          owners, py::cast(&group, py::return_value_policy::reference),
          py::cast(pool))),
      [](py::object *value) {
        py::gil_scoped_acquire gil;
        delete value;
      });
  group.executing = true;
  struct Reset {
    bool &value;
    ~Reset() { value = false; }
  } reset{group.executing};
  std::optional<reloc::TransferError> error;
  std::shared_ptr<reloc::dispatch::Completion> completion;
  {
    py::gil_scoped_release release;
    if constexpr (Async) {
      if (!resources)
        resources = std::make_shared<reloc::dispatch::Resources>(0);
      auto submitted = resources->submit(group, options, token);
      if (auto *failure = std::get_if<reloc::TransferError>(&submitted))
        error = *failure;
      else
        completion = std::get<std::shared_ptr<reloc::dispatch::Completion>>(
            std::move(submitted));
    } else if (resources)
      error = resources->execute(group, options, token).error;
    else {
      reloc::dispatch::Resources ephemeral(0);
      error = ephemeral.execute(group, options, token).error;
    }
  }
  if (error) {
    group.failed = true;
    raise(*error);
  }
  if constexpr (Async)
    return py::cast(std::move(completion));
  return groupReport(group);
}

template <typename Plan>
py::dict selectDispatch(const Plan &bound, const std::string &direction,
                        const std::string &device, const std::string &policy,
                        const reloc::costmodel::CostModel *calibration,
                        int threads, const std::string &implementation,
                        const reloc::costmodel::TypedCosts *completed) {
  if (device != "host" && device != "cuda")
    throw py::value_error("device must be 'host' or 'cuda', got '" + device +
                          "'");
  if (threads < 1)
    throw py::value_error("threads must be >= 1");
  reloc::dispatch::Options options;
  options.policy = parsePolicy(policy);
  options.model = calibration;
  options.threads = threads;
  options.cuda = device == "cuda";
  options.implementation = implementation;
  options.completed = completed;
  const auto &program = checkedProgram(bound);
  auto dir = parseDirection(direction);
  auto selected = reloc::dispatch::selectImplementation(program, dir, options);
  if (auto *error = std::get_if<reloc::TransferError>(&selected))
    raise(*error);
  const auto &choice = std::get<reloc::dispatch::Selection>(selected);
  py::dict out = rowDict(choice.row, reloc::dispatch::hasTypedId(program)
                                         ? std::optional{dir}
                                         : std::nullopt);
  out["policy"] = choice.policy;
  out["placement_reason"] = choice.reason;
  return out;
}

reloc::dispatch::DispatchTemplate
prepareTemplate(const reloc::TypedBoundPlan &bound,
                const std::string &direction, const std::string &device,
                const std::string &policy,
                const reloc::costmodel::CostModel *calibration, int threads,
                const std::string &implementation,
                const reloc::costmodel::TypedCosts *completed) {
  if (device != "host" && device != "cuda")
    throw py::value_error("device must be 'host' or 'cuda'");
  if (threads < 1)
    throw py::value_error("threads must be >= 1");
  reloc::dispatch::Options options;
  options.policy = parsePolicy(policy);
  options.model = calibration;
  options.threads = threads;
  options.cuda = device == "cuda";
  options.implementation = implementation;
  options.completed = completed;
  auto prepared = reloc::dispatch::prepareDispatchTemplate(
      bound, parseDirection(direction), options);
  if (auto *error = std::get_if<reloc::TransferError>(&prepared))
    raise(*error);
  return std::get<reloc::dispatch::DispatchTemplate>(std::move(prepared));
}

reloc::dispatch::DispatchRequest
fromTemplate(const reloc::dispatch::DispatchTemplate &prepared,
             const reloc::BufferView &source,
             const reloc::BufferView &destination) {
  auto request =
      reloc::dispatch::prepareDispatch(prepared, source, destination);
  if (auto *error = std::get_if<reloc::TransferError>(&request))
    raise(*error);
  return std::get<reloc::dispatch::DispatchRequest>(std::move(request));
}

py::dict prefoldSpec(const reloc::TypedBoundPlan &bound) {
  auto spec = reloc::dispatch::prefoldSpecFor(bound);
  if (auto *error = std::get_if<reloc::TransferError>(&spec))
    raise(*error);
  const auto &value = std::get<reloc::dispatch::PrefoldSpec>(spec);
  py::dict out;
  out["output_spec"] = value.spec == reloc::prefold::OutputSpec::S8GatherQuant
                           ? "s8_gather_quant"
                           : "s8_quant_pack";
  out["channels"] = static_cast<int64_t>(value.invScales.size());
  out["inv_scales"] =
      py::bytes(reinterpret_cast<const char *>(value.invScales.data()),
                value.invScales.size() * sizeof(float));
  return out;
}

} // namespace

void registerDispatchBindings(py::module_ &m) {
  m.def(
      "typed_cost_context",
      [](const reloc::TypedBoundPlan &bound, const std::string &direction,
         const std::string &device, const std::string &target,
         const std::string &state, int threads) {
        if (device != "cuda" && device != "host")
          throw py::value_error("device must be 'host' or 'cuda'");
        return reloc::costmodel::CostContext::forTyped(
            bound, parseDirection(direction), device == "cuda", threads, target,
            state);
      },
      py::arg("bound"), py::arg("direction"), py::arg("device"), py::kw_only(),
      py::arg("target"), py::arg("state"), py::arg("threads") = 8,
      "Exact completed-dispatch identity, including bound parameters.");
  py::class_<reloc::typed::Program>(m, "TypedProgram");
  m.def(
      "prepare_index_select_program",
      [](const reloc::IndexedBoundPlan &bound,
         const reloc::BufferView &source) {
        auto prepared = reloc::dispatch::prepareIndexSelect(bound, source);
        if (auto *error = std::get_if<reloc::TransferError>(&prepared))
          raise(*error);
        return std::get<reloc::typed::Program>(std::move(prepared));
      },
      py::arg("bound"), py::arg("source"));
  m.def(
      "prepare_typed_program",
      [](const reloc::TypedBoundPlan &p) { return checkedProgram(p); },
      py::arg("bound"));
  m.def(
      "prepare_pooled_program",
      [](const std::vector<reloc::BufferView> &tables,
         const std::vector<std::pair<uintptr_t, int64_t>> &indices,
         const std::vector<std::pair<uintptr_t, int64_t>> &offsets,
         int64_t bags, int64_t dim, const std::string &outputDtype) {
        bool narrow;
        if (outputDtype == "float16")
          narrow = true;
        else if (outputDtype == "float32")
          narrow = false;
        else
          throw py::value_error(
              "pooled output dtype must be float16 or float32");
        auto operand = [](const std::vector<std::pair<uintptr_t, int64_t>> &v) {
          std::vector<reloc::dispatch::PooledOperand> out;
          out.reserve(v.size());
          for (const auto &[pointer, count] : v)
            out.push_back({reinterpret_cast<const int64_t *>(pointer), count});
          return out;
        };
        std::variant<reloc::typed::Program, reloc::TransferError> prepared;
        {
          py::gil_scoped_release release;
          prepared = reloc::dispatch::preparePooledBags(
              tables, operand(indices), operand(offsets), bags, dim, narrow);
        }
        if (auto *error = std::get_if<reloc::TransferError>(&prepared))
          raise(*error);
        return std::get<reloc::typed::Program>(std::move(prepared));
      },
      py::arg("tables"), py::arg("indices"), py::arg("offsets"),
      py::arg("bags"), py::arg("dim"), py::arg("output_dtype"),
      "Fused embedding-bag sum producer over host tables: indices/offsets are "
      "(int64 pointer, count) pairs the caller keeps alive until completion.");
  using Template = reloc::dispatch::DispatchTemplate;
  py::class_<Template>(m, "DispatchTemplate")
      .def_property_readonly(
          "program",
          [](const Template &t) -> const reloc::typed::Program & {
            return t.program;
          },
          py::return_value_policy::reference_internal)
      .def_property_readonly("capability",
                             [](const Template &t) {
                               return capabilityDict(t.capability, t.direction);
                             })
      .def_property_readonly("cost_decision",
                             [](const Template &t) -> py::object {
                               if (!t.selection.decision)
                                 return py::none();
                               return typedDecisionReport(
                                   *t.selection.decision);
                             })
      .def_property_readonly("selection", [](const Template &t) {
        py::dict result = rowDict(t.selection.row, t.direction);
        result["policy"] = t.selection.policy;
        result["placement_reason"] = t.selection.reason;
        return result;
      });
  m.def(
      "prepare_dispatch_template_from_program",
      [](const reloc::typed::Program &program, const std::string &direction,
         int threads, const std::string &implementation) {
        if (threads < 1)
          throw py::value_error("threads must be >= 1");
        reloc::dispatch::Options options;
        options.policy = reloc::dispatch::Policy::Auto;
        options.threads = threads;
        options.cuda = true;
        options.implementation = implementation;
        reloc::dispatch::DispatchTemplate result;
        result.program = program;
        result.direction = parseDirection(direction);
        result.cuda = true;
        result.capability = reloc::dispatch::queryCapability(
            result.program, result.direction, true);
        auto selected = reloc::dispatch::selectImplementation(
            result.program, result.direction, options);
        if (auto *error = std::get_if<reloc::TransferError>(&selected))
          raise(*error);
        result.selection = std::get<reloc::dispatch::Selection>(selected);
        return result;
      },
      py::arg("program"), py::arg("direction"), py::kw_only(),
      py::arg("threads") = 8, py::arg("implementation") = "",
      "A CUDA dispatch template over an already prepared program (indexed "
      "or pooled producers), for group submission.");
  m.def("prepare_dispatch_template", &prepareTemplate, py::arg("bound"),
        py::arg("direction"), py::arg("device") = "host", py::kw_only(),
        py::arg("policy") = "auto",
        py::arg("calibration") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("threads") = 8, py::arg("implementation") = "",
        py::arg("completed") = py::none(),
        "Prepare immutable checked arithmetic, capability and selection, "
        "without views or execution state.");
  m.def("prepare_dispatch_from_template", &fromTemplate, py::arg("prepared"),
        py::arg("source"), py::arg("destination"),
        "Validate fresh views and create an independent single-use request; "
        "never reselect a row.");
  using Group = reloc::dispatch::GroupRequest;
  py::class_<Group>(m, "DispatchGroup")
      .def_readonly("rebind_count", &Group::rebindCount)
      .def_readonly("failed", &Group::failed)
      .def_property_readonly(
          "consumed", [](const Group &g) { return g.executing || g.consumed; })
      .def_property_readonly("report", [](const Group &g) {
        if (g.executing || g.pending->load())
          throw py::value_error("report is unavailable during execution");
        return groupReport(g);
      });
  m.def("rebind_dispatch_group", &rebindGroup, py::arg("group"),
        py::arg("bindings"),
        "Rebind compact storage declarations after the bridge validates "
        "invariant metadata.");
  py::class_<GroupReportSnapshot>(m, "GroupReportSnapshot")
      .def_property_readonly("report", &GroupReportSnapshot::report);
  py::class_<GroupCounters>(m, "GroupCounters")
      .def(py::init<>())
      .def("capture", &GroupCounters::capture, py::arg("group"))
      .def("stats", &GroupCounters::stats);
  m.def("prepare_dispatch_group", &prepareGroup, py::arg("entries"),
        "Validate fresh (template or layout bound, source, destination, "
        "direction) entries together.");
  m.def("execute_dispatch_group", &executeGroupPy<false>, py::arg("group"),
        py::kw_only(), py::arg("caller_stream") = py::none(),
        py::arg("gather_threads") = 8, py::arg("gather_pool") = nullptr,
        py::arg("pinning") = "auto", py::arg("min_pinned_bytes") = py::none(),
        py::arg("max_scratch_bytes") = size_t(64) << 20,
        py::arg("resources") = nullptr, py::arg("owners") = py::none(),
        py::arg("device_layout") = false, py::arg("n_buffers") = 1,
        py::arg("chunked_members") = false,
        "Submit a consumer-sized group on one owned queue and complete once; "
        "never reuse requests.");
  using Completion = reloc::dispatch::Completion;
  py::class_<Completion, std::shared_ptr<Completion>>(m, "DispatchCompletion")
      .def("wait",
           [](Completion &work) {
             reloc::TransferOutcome outcome;
             {
               py::gil_scoped_release release;
               outcome = work.wait();
             }
             if (outcome.error)
               raise(*outcome.error);
           })
      .def("query",
           [](Completion &work) {
             std::variant<bool, reloc::TransferError> result;
             {
               py::gil_scoped_release release;
               result = work.query();
             }
             if (auto *error = std::get_if<reloc::TransferError>(&result))
               raise(*error);
             return std::get<bool>(result);
           })
      .def(
          "wait_stream",
          [](Completion &work, uintptr_t stream) {
            std::optional<reloc::TransferError> error;
            {
              py::gil_scoped_release release;
              error = work.waitStream(reinterpret_cast<const void *>(stream));
            }
            if (error)
              raise(*error);
          },
          py::arg("stream"))
      .def("__reduce_ex__", [](const Completion &, int) {
        throw py::type_error("dispatch completions cannot be serialized");
      });
  m.def("submit_dispatch_group", &executeGroupPy<true>, py::arg("group"),
        py::kw_only(), py::arg("caller_stream") = py::none(),
        py::arg("gather_threads") = 8, py::arg("gather_pool") = nullptr,
        py::arg("pinning") = "auto", py::arg("min_pinned_bytes") = py::none(),
        py::arg("max_scratch_bytes") = size_t(64) << 20,
        py::arg("resources") = nullptr, py::arg("owners") = py::none(),
        py::arg("device_layout") = false, py::arg("n_buffers") = 2,
        py::arg("chunked_members") = false,
        "Enqueue a group and return an owned completion; CPU preparation is "
        "synchronous. With chunked_members, typed CPU-stage uploads use an "
        "n_buffers-slot chunk ring whose completion the group's event covers "
        "(slot reuse waits for earlier chunks: only for groups not ordered "
        "behind foreign GPU work).");
  using Resources = reloc::dispatch::Resources;
  py::class_<Resources, std::shared_ptr<Resources>>(m, "DispatchResources")
      .def(py::init<size_t, size_t, unsigned, unsigned, unsigned, unsigned,
                    std::optional<uint64_t>>(),
           py::kw_only(), py::arg("max_retained_bytes") = size_t(64) << 20,
           py::arg("max_live_bytes") = 0,
           py::arg("max_background_workers") = 64, py::arg("max_streams") = 8,
           py::arg("max_contexts") = 1, py::arg("max_contexts_per_device") = 1,
           py::arg("acquire_timeout_ms") = py::none())
      .def("stats",
           [](Resources &r) {
             reloc::dispatch::ResourceStats s;
             {
               py::gil_scoped_release release;
               s = r.stats();
             }
             py::dict out;
             out["requests"] = s.requests;
             out["hits"] = s.hits;
             out["context_creations"] = s.contexts;
             out["device_allocations"] = s.deviceAllocations;
             out["host_allocations"] = s.hostAllocations;
             out["frees"] = s.frees;
             out["copy_calls"] = s.copyCalls;
             out["event_records"] = s.eventRecords;
             out["event_waits"] = s.eventWaits;
             out["caller_waits"] = s.callerWaits;
             out["peak_live_bytes"] = s.peakLiveBytes;
             out["retained_bytes"] = s.retainedBytes;
             out["device_bytes"] = s.deviceBytes;
             out["host_bytes"] = s.hostBytes;
             out["background_workers"] = s.backgroundWorkers;
             out["streams"] = s.streams;
             out["closed"] = s.closed;
             out["quarantined"] = s.quarantined;
             out["process_valid"] = s.processValid;
             out["live_bytes"] = s.liveBytes;
             out["active_contexts"] = s.activeContexts;
             out["peak_active_contexts"] = s.peakActiveContexts;
             out["queued"] = s.queued;
             out["admission_waits"] = s.admissionWaits;
             out["evictions"] = s.evictions;
             py::dict limits;
             limits["retained_bytes"] = s.retainedLimit;
             limits["live_bytes"] = s.liveLimit;
             limits["background_workers"] = s.workerLimit;
             limits["streams"] = s.streamLimit;
             limits["contexts"] = s.contextLimit;
             limits["contexts_per_device"] = s.perDeviceLimit;
             out["limits"] = limits;
             py::list contexts;
             for (const auto &c : s.contextDetails) {
               py::dict row;
               row["device"] = c.device;
               row["active"] = c.active;
               row["background_workers"] = c.backgroundWorkers;
               row["borrowed_workers"] = c.borrowedWorkers;
               row["streams"] = c.streams;
               row["retained_bytes"] = c.retainedBytes;
               row["retained_limit"] = c.retainedLimit;
               row["live_limit"] = c.liveLimit;
               py::list cpus;
               for (size_t word = 0; word < c.affinity.size(); ++word)
                 for (unsigned bit = 0; bit < sizeof(unsigned long) * 8; ++bit)
                   if (c.affinity[word] & (1ul << bit))
                     cpus.append(word * sizeof(unsigned long) * 8 + bit);
               row["affinity"] = cpus;
               contexts.append(row);
             }
             out["contexts"] = contexts;
             return out;
           })
      .def("clear",
           [](Resources &r) {
             std::optional<reloc::TransferError> error;
             {
               py::gil_scoped_release release;
               error = r.clear();
             }
             if (error)
               raise(*error);
           })
      .def("close",
           [](Resources &r) {
             std::optional<reloc::TransferError> error;
             {
               py::gil_scoped_release release;
               error = r.close();
             }
             if (error)
               raise(*error);
           })
      .def("__reduce_ex__", [](const Resources &, int) {
        throw py::type_error("dispatch resources cannot be serialized");
      });
  py::class_<reloc::dispatch::DispatchRequest>(
      m, "DispatchRequest",
      "A prepared, single-use typed dispatch: the checked program, both "
      "views, the selected implementation and the scalar report.")
      .def_property_readonly("report",
                             [](const reloc::dispatch::DispatchRequest &r) {
                               if (r.executing)
                                 throw py::value_error(
                                     "report is unavailable during execution");
                               return reportDict(r.report);
                             })
      .def_property_readonly("implementation",
                             [](const reloc::dispatch::DispatchRequest &r) {
                               return r.selected.label();
                             })
      .def_property_readonly("direction",
                             [](const reloc::dispatch::DispatchRequest &r) {
                               return directionName(r.direction);
                             })
      .def_property_readonly("consumed",
                             [](const reloc::dispatch::DispatchRequest &r) {
                               return r.executing || r.consumed;
                             })
      .def_readonly("source", &reloc::dispatch::DispatchRequest::source)
      .def_readonly("destination",
                    &reloc::dispatch::DispatchRequest::destination);

  m.def("query_capability", &queryCapability<reloc::TypedBoundPlan>,
        py::arg("bound"), py::arg("direction"), py::arg("device") = "host",
        "Pure capability query for a typed bound plan: {'eligible': [rows "
        "with implementation/wire_boundary/wire_bytes/method], 'excluded': "
        "[{implementation, reason}]}. `device` is the device end ('host' or "
        "'cuda'). Consults no cost model; raises TransferError when no "
        "reference path exists (unsupported_stage).");
  m.def("query_capability", &queryCapability<reloc::typed::Program>,
        py::arg("bound"), py::arg("direction"), py::arg("device") = "host",
        "Pure capability query for a typed bound plan: {'eligible': [rows "
        "with implementation/wire_boundary/wire_bytes/method], 'excluded': "
        "[{implementation, reason}]}. `device` is the device end ('host' or "
        "'cuda'). Consults no cost model; raises TransferError when no "
        "reference path exists (unsupported_stage).");
  m.def("select_dispatch", &selectDispatch<reloc::TypedBoundPlan>,
        py::arg("bound"), py::arg("direction"), py::arg("device") = "host",
        py::kw_only(), py::arg("policy") = "auto",
        py::arg("calibration") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("threads") = 8, py::arg("implementation") = "",
        py::arg("completed") = py::none(),
        "Pure selection without buffers: the row the policy picks for this "
        "program, direction and device end, with 'policy' and "
        "'placement_reason'. A bridge fixes the row here and forces exactly "
        "it in prepare_dispatch once the destination exists.");
  m.def("select_dispatch", &selectDispatch<reloc::typed::Program>,
        py::arg("bound"), py::arg("direction"), py::arg("device") = "host",
        py::kw_only(), py::arg("policy") = "auto",
        py::arg("calibration") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("threads") = 8, py::arg("implementation") = "",
        py::arg("completed") = py::none(),
        "Pure selection without buffers: the row the policy picks for this "
        "program, direction and device end, with 'policy' and "
        "'placement_reason'. A bridge fixes the row here and forces exactly "
        "it in prepare_dispatch once the destination exists.");
  m.def("prepare_dispatch", &prepareDispatch<reloc::TypedBoundPlan>,
        py::arg("bound"), py::arg("source"), py::arg("destination"),
        py::arg("direction"), py::kw_only(), py::arg("policy") = "auto",
        py::arg("calibration") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("threads") = 8, py::arg("implementation") = "",
        py::arg("completed") = py::none(),
        "Validate the typed program and both dense views, enumerate the "
        "eligible rows and select one: policy 'original_cpu' forces the CPU "
        "reference pipeline, 'auto' consults `calibration` when given and "
        "otherwise takes the reference with a recorded reason; "
        "`implementation` forces an eligible row by label. Raises "
        "TransferError('<code>: <detail>'); allocates and launches nothing.");
  m.def("prepare_dispatch", &prepareDispatch<reloc::typed::Program>,
        py::arg("bound"), py::arg("source"), py::arg("destination"),
        py::arg("direction"), py::kw_only(), py::arg("policy") = "auto",
        py::arg("calibration") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("threads") = 8, py::arg("implementation") = "",
        py::arg("completed") = py::none(),
        "Validate the typed program and both dense views, enumerate the "
        "eligible rows and select one: policy 'original_cpu' forces the CPU "
        "reference pipeline, 'auto' consults `calibration` when given and "
        "otherwise takes the reference with a recorded reason; "
        "`implementation` forces an eligible row by label. Raises "
        "TransferError('<code>: <detail>'); allocates and launches nothing.");
  m.def("execute_dispatch", &executeDispatchPy, py::arg("request"),
        py::kw_only(), py::arg("caller_stream") = py::none(),
        py::arg("n_buffers") = 2, py::arg("n_streams") = 2,
        py::arg("gather_threads") = 1, py::arg("gather_pool") = nullptr,
        py::arg("pinning") = "auto", py::arg("min_pinned_bytes") = py::none(),
        py::arg("direct_dense_upload") = true, py::arg("pipeline") = true,
        py::arg("chunk_size") = 0, py::arg("resources") = nullptr,
        py::arg("owners") = py::none(),
        py::arg("report_indexed_schedules") = false,
        py::arg("auto_indexed_h2d") = false,
        py::arg("indexed_calibration") = nullptr,
        "Run the selected row and block until this request's work completed; "
        "returns the report with payload_bytes_transferred filled in. "
        "caller_stream orders every private stream after the caller's "
        "producer stream. Raises TransferError; never tries another path.");
  m.def("typed_prefold_spec", &prefoldSpec, py::arg("bound"),
        "R3's prefold capability for T4: when the typed program is exactly "
        "one symmetric_rne quantize the existing S8 prefolder implements, "
        "returns {'output_spec', 'channels', 'inv_scales' (f32 bytes formed "
        "from the declared scales)}; raises TransferError("
        "'prefold_unavailable: <reason>') otherwise.");
}
