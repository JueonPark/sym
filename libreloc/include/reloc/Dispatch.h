//===- Dispatch.h - plan-driven typed transform dispatch --------*- C++ -*-===//
//
// R3 (issue #147): execute C3's typed bound plans through qualified paths.
// Capability is a pure question answered from the checked program alone
// (which implementations are semantically equivalent to the reference and
// actually exist for this direction and device); policy chooses among the
// eligible ones (`original_cpu` forces the CPU reference pipeline, `auto`
// consults the central cost model and translates its advice to an eligible
// row or falls back with a recorded reason); execution runs exactly the
// selected row through R2's CopyBackend and reports what it moved. Cost
// estimates never grant capability, and no path may change the requested
// precision or skip a stage. Torch/MLIR-free; CUDA rows exist only under
// RELOC_ENABLE_CUDA and need a CudaBackend.
//
//===----------------------------------------------------------------------===//

#ifndef RELOC_DISPATCH_H
#define RELOC_DISPATCH_H

#include "reloc/Backend.h"
#include "reloc/CostModel.h"
#include "reloc/Prefold.h"
#include "reloc/Transfer.h"
#include "reloc/TypedExecute.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace reloc {
namespace costmodel {
struct TypedCosts;
struct ImplementationDecision;
} // namespace costmodel
namespace dispatch {

/// Prepare a bound wire-v2 program against the physical host source.
/// All selection/cast semantics come from the compiler plan and binder.
std::variant<typed::Program, TransferError>
prepareIndexSelect(const IndexedBoundPlan &bound, const BufferView &source);

/// A fused embedding-bag producer: `tables[t]` is a dense float32
/// [rows_t, dim] host view, `indices[t]`/`offsets[t]` the table's bag
/// operands (int64, EmbeddingBag semantics without include_last_offset).
/// The result is the dense [bags, tables, dim] tensor of bag sums, in
/// float32 or (``narrow``) float16 with IEEE round-to-nearest-even. Only the
/// CPU reference row executes it; the caller keeps every operand alive and
/// unchanged until the request completed.
struct PooledOperand {
  const int64_t *values = nullptr;
  int64_t count = 0;
};
std::variant<typed::Program, TransferError>
preparePooledBags(const std::vector<BufferView> &tables,
                  const std::vector<PooledOperand> &indices,
                  const std::vector<PooledOperand> &offsets, int64_t bags,
                  int64_t dim, bool narrow);

/// `OriginalCpu`: the declared layout and every stage run on the CPU, then
/// the necessary cross-device copy (transform then H2D, or D2H of the
/// logical source then the forward CPU transform). `Auto`: enumerate the
/// eligible equivalent rows, consult the cost model when one is given, and
/// otherwise take the CPU baseline.
enum class Policy { OriginalCpu, Auto };

/// Row identifiers (docs/runtime-dispatch.md capability table).
inline constexpr const char *kCpuReference = "cpu_reference";
inline constexpr const char *kCpuStagesCudaStages = "cpu_stages_cuda_stages";
inline constexpr const char *kCudaStagesThenCpu = "cuda_stages_then_cpu";
inline constexpr const char *kCudaDequantRelocate = "cuda_dequant_relocate";
inline constexpr const char *kCudaRelocateF32 = "cuda_relocate_f32";

/// Whether a grouped layout transfer can use the CUDA layout kernel.
bool deviceLayoutEligible(const BoundPlan &);

/// Indexed, masked and pooled producers have separate wire contracts.
inline bool hasTypedId(const typed::Program &program) {
  return !program.indexedSourceRows && program.mask.empty() &&
         program.pooledTables.empty();
}

/// Direction and provider revision are part of the completed-cost identity.
/// The original label remains valid for diagnostics and explicit routing.
std::string typedId(TransferDirection, const std::string &label);

/// One executable path with the stage partition it uses. The wire tensor is
/// the tensor at `wireBoundary`, in the result layout (padded) or the
/// source layout (pad-free); `wireBytes` is what crosses the link.
struct Implementation {
  std::string id;
  uint32_t wireBoundary = 0;
  bool wireResultLayout = true;
  int64_t wireBytes = 0;
  int64_t deviceTempBytes = 0; // device scratch the row allocates itself
  std::string method;          // cost-model class: "A" or "B"
  /// "<id>" for whole-program rows, "<id>@<boundary>" for partitions.
  std::string label() const;
};

struct Exclusion {
  std::string id; // label of the row that is not available
  std::string reason;
};

struct Capability {
  std::vector<Implementation> eligible;
  std::vector<Exclusion> excluded;
};

/// Pure capability query: which rows can run `program` in `direction` when
/// the device end is (`cuda`) a CUDA backend. Never consults a cost model.
Capability queryCapability(const typed::Program &program,
                           TransferDirection direction, bool cuda);

/// One indexed upload alternative evaluated against the leased context.
/// An empty exclusion means it fits. Capacity counters describe staging
/// slots including reuse and growth. Peak and retained cover the context.
struct IndexedSchedule {
  std::string mode, exclusion;
  size_t targetBytes = 0, chunks = 0, chunkBytes = 0, tailBytes = 0;
  size_t buffers = 0, streams = 0, threads = 0;
  size_t pinnedBytes = 0, pageableBytes = 0, reusedBuffers = 0;
  size_t peakLiveBytes = 0, retainedBytes = 0;
};

/// Costs cover the producer and upload after binding. Observations are
/// collected once, on the execution lease that made the decision.
struct IndexedDecision {
  IndexedSchedule selected;
  std::string reason, evidence;
  double producerUs = 0, submitUs = 0, copyUs = 0, estimateUs = 0;
  uint64_t decisionNs = 0, actualCopies = 0;
  size_t peakLiveBytes = 0, retainedBytes = 0;
  size_t peakPinnedBytes = 0, retainedPinnedBytes = 0;
};

/// The scalar-only execution report (no live references, no pointers).
struct Report {
  std::string implementation; // Implementation::label()
  std::string policy; // "original_cpu", "auto", "completed" or "explicit"
  std::string placementReason;
  std::string method; // "A", "B" or ""
  uint32_t wireBoundary = 0;
  int64_t sourceBytes = 0;
  int64_t wireBytes = 0;
  int64_t destinationBytes = 0;
  int64_t parameterBytes = 0;
  /// Observed link traffic of the executed row: the wire tensor plus every
  /// device parameter upload the row needed. Set by executeDispatch.
  int64_t payloadBytesTransferred = 0;
  int64_t deviceTempBytes = 0;
  uint32_t artifactVersion = 1; // the typed wire format version
  bool executed = false;
  std::string hostPipeline = "not_applicable";
  std::string hostKernel = "not_applicable";
  size_t hostChunks = 0, hostChunkBytes = 0, hostBuffers = 0;
  std::vector<StagingDecision> staging;
  std::string implementationId = {}; // direction-scoped typed ID
  /// Opt-in only. The configured schedule comes first, followed by unranked
  /// alternatives. Reporting does not select a different schedule.
  std::vector<IndexedSchedule> indexedSchedules;
  std::optional<IndexedDecision> indexedDecision;
};

struct Options {
  Policy policy = Policy::Auto;
  /// Central cost model (optional). Advice only: it ranks eligible rows.
  const costmodel::CostModel *model = nullptr;
  int threads = 8; // the cost model's CPU thread key
  /// The device end will be a CudaBackend (enables the CUDA rows).
  bool cuda = false;
  /// Explicit row selection by label (tests, conformance evidence); must be
  /// eligible or preparation fails with implementation_unavailable.
  std::string implementation;
  /// Borrowed for selection only. Never read during execution.
  const costmodel::TypedCosts *completed = nullptr;
};

/// A prepared, single-use request: the checked program, both views, the
/// selected row and the report skeleton.
struct DispatchRequest {
  typed::Program program;
  BufferView source;
  BufferView destination;
  TransferDirection direction = TransferDirection::HostToDevice;
  Implementation selected;
  Report report;
  bool consumed = false;
  bool executing = false; // Python entry guard, held while the GIL is released
};

/// The outcome of applying a policy to the eligible rows.
struct Selection {
  Implementation row;
  std::string policy; // "original_cpu", "auto", "completed" or "explicit"
  std::string reason; // stable placement reason
  std::shared_ptr<const costmodel::ImplementationDecision> decision = nullptr;
};

/// Immutable after prepareDispatchTemplate: checked arithmetic and a policy
/// decision, with no buffer pointers, stream, resources or consumed state.
/// Parameters are owned value snapshots. A new request validates fresh views
/// on every use. The Python binding exposes only read-only observations.
struct DispatchTemplate {
  typed::Program program;
  Capability capability;
  Selection selection;
  TransferDirection direction = TransferDirection::HostToDevice;
  bool cuda = false;
};

std::variant<DispatchTemplate, TransferError>
prepareDispatchTemplate(const TypedBoundPlan &, TransferDirection,
                        const Options &);
std::variant<DispatchRequest, TransferError>
prepareDispatch(const DispatchTemplate &, const BufferView &,
                const BufferView &);

/// Explicit consumer-sized group. Plans remain pointer-free; each invocation
/// supplies fresh views. All items use one CUDA device and complete together.
/// Layout entries use the same forward gather as the individual transfer API.
struct GroupEntry {
  std::variant<DispatchTemplate, BoundPlan> plan;
  BufferView source, destination;
  TransferDirection direction = TransferDirection::HostToDevice;
};
struct GroupReport {
  uint64_t payloadCopyCalls = 0, parameterUploads = 0, parameterReuses = 0;
  uint64_t parameterUploadBytes = 0, hostTransformBytes = 0;
  uint64_t packingBytes = 0; // payloads are not coalesced by this API
  uint64_t kernelLaunches = 0, outputBytes = 0;
  uint64_t copyCalls = 0, eventRecords = 0, eventWaits = 0, callerWaits = 0;
  size_t scratchPeakBytes = 0;
  std::vector<StagingDecision> staging;
  std::string implementationId = {}; // direction-scoped typed ID
};
struct GroupRequest {
  std::vector<std::variant<DispatchRequest, TransferRequest>> items;
  std::vector<Report> reports;
  GroupReport report;
  int device = -1;
  bool consumed = false, executing = false;
  bool failed = false;
  // Stable shared flag across moves; reports are immutable once it clears.
  std::shared_ptr<std::atomic<bool>> pending =
      std::make_shared<std::atomic<bool>>(false);
  // Populated only by prepareReusableDispatchGroup; the one-shot path does
  // not copy report skeletons or retain reusable binding metadata.
  std::vector<Report> initialReports;
  std::vector<std::pair<size_t, size_t>> bindingSpans;
  std::shared_ptr<const void> bindingIdentity;
  uint64_t rebindCount = 0;
};
/// Validate the entire group before any allocation/submission; at most 256
/// items, one device, no destination aliases with other outputs or inputs.
std::variant<GroupRequest, TransferError>
prepareDispatchGroup(const std::vector<GroupEntry> &);

/// Storage of a fresh buffer with the prepared view's exact metadata. A
/// framework bridge must validate dtype/shape/strides/device before supplying
/// this compact declaration. Values are always read from the supplied base.
struct BufferBinding {
  uintptr_t base = 0;
  size_t capacityBytes = 0, offsetBytes = 0;
};
struct GroupBinding {
  BufferBinding source, destination;
};
std::variant<GroupRequest, TransferError>
prepareReusableDispatchGroup(const std::vector<GroupEntry> &);
/// Reject pending/failed groups, invalid capacities and aliases atomically.
/// Successfully completed (or never submitted) slots may be rebound. Reports
/// are per invocation; callers must snapshot any report they wish to retain.
std::optional<TransferError>
rebindDispatchGroup(GroupRequest &, const std::vector<GroupBinding> &);

/// Pure selection without views: capability for `direction`/`options.cuda`,
/// then the policy. Lets a bridge fix the row at preparation time and force
/// exactly that row when the destination exists (Options::implementation).
/// Fails with the program's own code or implementation_unavailable.
std::variant<Selection, TransferError>
selectImplementation(const TypedBoundPlan &plan, TransferDirection direction,
                     const Options &options);

/// Reuse checked arithmetic within one invocation. Program must come from
/// typed::prepareProgram; parameters are still freshly bound each invocation.
std::variant<Selection, TransferError>
selectImplementation(const typed::Program &, TransferDirection,
                     const Options &);
std::variant<DispatchRequest, TransferError>
prepareDispatch(const typed::Program &, const BufferView &, const BufferView &,
                TransferDirection, const Options &);

/// Validate the typed program and both views, enumerate capability, apply
/// the policy. Fails (TransferError) with: the program's own code
/// (unsupported_stage, invalid_parameter), invalid_view / unsupported_layout
/// / insufficient_capacity / integer_overflow / plan_mismatch /
/// direction_mismatch for the views, or implementation_unavailable when the
/// forced baseline or an explicit row is not eligible. Allocates and
/// launches nothing.
std::variant<DispatchRequest, TransferError>
prepareDispatch(const TypedBoundPlan &plan, const BufferView &source,
                const BufferView &destination, TransferDirection direction,
                const Options &options);

/// Run the selected row through `backend` and block until this request's
/// work completed. Marks the request consumed before launching; a consumed
/// request fails with already_executed. CUDA rows need a CudaBackend
/// (backend_mismatch otherwise). Backend and kernel failures surface as
/// backend_failure; reference-path failures keep their own code. No second
/// path is tried after data dispatch. Never throws.
std::optional<TransferError> executeDispatch(DispatchRequest &request,
                                             CopyBackend &backend,
                                             const TransferOptions &options);

//===----------------------------------------------------------------------===//
// Prefold capability (Task 4, shared with T4)
//===----------------------------------------------------------------------===//

/// The existing S8 prefolder variant a typed program maps onto, with the
/// reciprocal scales it needs, formed once from the DECLARED scales (a
/// caller never supplies reciprocals on the typed path).
struct PrefoldSpec {
  prefold::OutputSpec spec = prefold::OutputSpec::S8GatherQuant;
  std::vector<float> invScales; // one per coalesced outer channel
};

/// Pure: succeeds only when the program is exactly one quantize
/// (symmetric_rne, f32 -> s8) whose channel the prefolder indexes (per
/// tensor, or the coalesced outer axis that is logical result axis 0), over
/// a pad-free, packed, rank >= 2 layout. Everything else is
/// TransferError{"prefold_unavailable", reason}; T4 then keeps the normal
/// layout preparation and never quantizes an f32 weight to use the
/// prefolder.
std::variant<PrefoldSpec, TransferError>
prefoldSpecFor(const TypedBoundPlan &plan);

} // namespace dispatch
} // namespace reloc

#endif // RELOC_DISPATCH_H
