#include "reloc/DispatchResources.h"
#include "DispatchGroupInternal.h"
#include "DispatchResourcePool.h"
#include "IndexedSchedule.h"
#include "TransferResourcePolicy.h"
#include "reloc/GatherPool.h"
#ifdef RELOC_ENABLE_CUDA
#include "reloc/CudaBackend.h"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace reloc::dispatch {
namespace {
TransferError fail(const char *code, const char *message) {
  return {code, message};
}
unsigned resourceThreads(const DispatchRequest *request,
                         const GroupRequest *group,
                         const TransferOptions &options) {
  auto gpuRow = [](const DispatchRequest &r) {
    return r.selected.id == kCudaDequantRelocate ||
           r.selected.id == kCudaRelocateF32;
  };
  const bool gpuOnly =
      (group || options.directDenseUpload) &&
      (request ? gpuRow(*request)
               : std::all_of(group->items.begin(), group->items.end(),
                             [&](const auto &item) {
                               const auto *r =
                                   std::get_if<DispatchRequest>(&item);
                               return r && gpuRow(*r);
                             }));
  unsigned threads = options.gather || gpuOnly ? 1 : options.gatherThreads;
  return threads ? threads : std::max(1u, std::thread::hardware_concurrency());
}
#ifdef RELOC_ENABLE_CUDA
// A freed scratch block is NOT made available within the same dispatch: a
// launch on another queue may still be reading it. Only finish() recycles it.
class ScratchBackend : public CudaBackend {
  struct Block : ScratchBlock {
    void *pointer;
  };
  std::vector<Block> blocks_;
  size_t live_ = 0;
  ScratchLimits limits_;
  std::string scratchError_;
  TransferOptions options_;
  size_t requestPeak_ = 0;
  size_t pinnedLive_ = 0, pinnedPeak_ = 0;
  std::shared_ptr<ScratchGauge> gauge_;
  void release(Block &b) {
    if (b.device)
      CudaBackend::freeDevice(b.pointer);
    else if (b.pinned)
      CudaBackend::freeStaging(b.pointer);
    else
      std::free(b.pointer);
    live_ -= b.bytes;
    if (b.pinned)
      pinnedLive_ -= b.bytes;
    gauge_->remove(b.bytes);
    ++frees;
    b.pointer = nullptr;
  }
  void *allocate(size_t bytes, bool device) {
    if (failed())
      return nullptr;
    const auto slot = reserveScratch(blocks_, live_, limits_, options_, bytes,
                                     device, [&](Block &b) { release(b); });
    if (!slot.exclusion.empty()) {
      scratchError_ = slot.exclusion == "overflow"
                          ? "typed scratch size overflow"
                          : "typed scratch live-byte limit exceeded";
      return nullptr;
    }
    if (failed())
      return nullptr;
    auto record = [&] {
      if (!device && options_.staging)
        options_.staging->push_back(slot.staging);
    };
    if (slot.staging.reused) {
      record();
      return blocks_[slot.index].pointer;
    }
    const auto capacity = slot.staging.capacityBytes;
    const auto pinned = slot.staging.pinned;
    blocks_.reserve(blocks_.size() + 1); // no throwing bookkeeping after alloc
    void *p = device   ? CudaBackend::allocDevice(capacity)
              : pinned ? CudaBackend::allocStaging(capacity)
                       : std::malloc(capacity);
    if (!p) {
      scratchError_ = "typed scratch allocation failed";
      return nullptr;
    }
    blocks_.push_back({{capacity, device, pinned, true}, p});
    live_ += capacity;
    if (pinned) {
      pinnedLive_ += capacity;
      pinnedPeak_ = std::max(pinnedPeak_, pinnedLive_);
    }
    gauge_->add(capacity);
    requestPeak_ = std::max(requestPeak_, live_);
    peakLiveBytes = std::max(peakLiveBytes, live_);
    if (device)
      ++deviceAllocations;
    else
      ++hostAllocations;
    record();
    return p;
  }

public:
  uint64_t deviceAllocations = 0, hostAllocations = 0, frees = 0;
  // Streaming uploads enqueue copies from worker threads.
  std::atomic<uint64_t> copyCalls{0}, eventRecords{0}, eventWaits{0},
      callerWaits{0};
  size_t peakLiveBytes = 0;
  ScratchBackend(int streams, int device, size_t retained, size_t live,
                 std::shared_ptr<ScratchGauge> gauge)
      : CudaBackend(streams, device), limits_{retained, live},
        gauge_(std::move(gauge)) {}
  ~ScratchBackend() override {
    for (auto &b : blocks_)
      release(b);
  }
  void begin(const TransferOptions &options) {
    options_ = options;
    options_.indexedCalibration = nullptr;
    // A smaller per-group live budget also excludes old idle capacity.
    const auto limit = limits_.effectiveLive(options);
    if (limit)
      trimScratch(
          blocks_, [&] { return live_ > limit; },
          [&](Block &b) { release(b); });
    requestPeak_ = live_;
    pinnedPeak_ = pinnedLive_;
  }
  void planSchedules(DispatchRequest &request,
                     TransferOptions &execution) const {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto wire = request.program.plan.layout;
    wire.elementSize =
        typed::widthAt(request.program, request.selected.wireBoundary);
    wire.totalBytes = request.selected.wireBytes;
    const unsigned threads =
        options_.gather ? options_.gather->threadCount() : 1;
    auto plans = indexedSchedules(wire, execution, threads, numQueues(),
                                  limits_, {blocks_.begin(), blocks_.end()});
    if (execution.autoIndexedH2D) {
      auto choice = selectIndexedSchedule(plans, execution);
      execution.autoIndexedH2D = false;
      choice.decisionNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              Clock::now() - start)
                              .count();
      request.report.indexedDecision = std::move(choice);
    }
    if (execution.reportIndexedSchedules)
      request.report.indexedSchedules = std::move(plans);
  }
  void recordSchedule(IndexedDecision &decision,
                      const ResourceStats &before) const {
    decision.actualCopies = copyCalls.load() - before.copyCalls;
    decision.peakLiveBytes = requestPeak_;
    decision.retainedBytes = live_;
    decision.peakPinnedBytes = pinnedPeak_;
    decision.retainedPinnedBytes = pinnedLive_;
  }
  size_t requestPeak() const { return requestPeak_; }
  void copyAsync(int queue, void *dst, const void *src, size_t bytes,
                 CopyDir dir) override {
    ++copyCalls;
    CudaBackend::copyAsync(queue, dst, src, bytes, dir);
  }
  EventHandle recordEvent(int queue) override {
    ++eventRecords;
    return CudaBackend::recordEvent(queue);
  }
  void waitEvent(EventHandle event) override {
    ++eventWaits;
    CudaBackend::waitEvent(event);
  }
  bool waitStream(const void *stream) override {
    ++callerWaits;
    return CudaBackend::waitStream(stream);
  }
  void addMetrics(ResourceStats &s) const {
    s.copyCalls += copyCalls;
    s.eventRecords += eventRecords;
    s.eventWaits += eventWaits;
    s.callerWaits += callerWaits;
    s.peakLiveBytes = std::max(s.peakLiveBytes, peakLiveBytes);
  }
  void endReporting() { options_.staging = nullptr; }
  void *allocDevice(size_t bytes) override { return allocate(bytes, true); }
  void freeDevice(void *) override {}
  void *allocStaging(size_t bytes) override { return allocate(bytes, false); }
  void freeStaging(void *) override {}
  bool failed() const override {
    return !scratchError_.empty() || CudaBackend::failed();
  }
  const std::string &error() const override {
    return scratchError_.empty() ? CudaBackend::error() : scratchError_;
  }
  void finish() {
    for (auto &b : blocks_)
      b.busy = false;
    trimScratch(
        blocks_, [&] { return live_ > limits_.retained; },
        [&](Block &b) { release(b); });
    // No request's caller stream or borrowed pool remains in an idle owner.
    options_ = {};
  }
  void snapshot(ResourceStats &s) const {
    addMetrics(s);
    s.retainedBytes = live_;
    s.deviceBytes = s.hostBytes = 0;
    for (auto &b : blocks_)
      (b.device ? s.deviceBytes : s.hostBytes) += b.bytes;
  }
};
struct Context : detail::QuarantineNode {
  ScratchBackend backend;
  std::unique_ptr<GatherPool> workers;
  std::vector<unsigned long> affinity;
  unsigned threads;
  std::shared_ptr<void> owners;
  Context(int streams, int device, size_t retained, size_t live,
          unsigned threads, std::vector<unsigned long> affinity,
          std::shared_ptr<ScratchGauge> gauge)
      : backend(streams, device, retained, live, std::move(gauge)),
        affinity(std::move(affinity)), threads(threads) {
    if (threads > 1 && !backend.failed())
      workers = std::make_unique<GatherPool>(threads);
  }
};
#endif
} // namespace

struct Completion::State {
  std::shared_ptr<Resources::Impl> owner;
  // Keep the caller's group, buffer owners, and borrowed worker pool alive.
  // Context also owns this token so unknown completion can quarantine it.
  std::shared_ptr<void> owners;
  // Release admission only after the engine mutex is unlocked, including
  // destructor, query and failure paths.
  std::shared_ptr<void> lease;
  GroupRequest *group = nullptr;
  std::vector<group_detail::HostCompletion> host;
  ResourceStats before;
  EventHandle event = 0;
  bool complete = false, hostResult = false;
  TransferOutcome outcome{std::nullopt, TransferCompletion::Pending};
  bool finishLocked(bool wait);
};

struct Resources::Impl {
  detail::ProcessIdentity process = detail::captureProcessIdentity();
  mutable std::mutex mu;
  size_t retainedLimit, liveLimit;
  unsigned maxWorkers, maxStreams;
  ResourceStats counters;
  std::shared_ptr<ScratchGauge> gauge;
  std::weak_ptr<Completion::State> pending;
#ifdef RELOC_ENABLE_CUDA
  std::unique_ptr<Context> context;
  void retire() {
    if (context) {
      context->backend.addMetrics(counters);
      counters.deviceAllocations += context->backend.deviceAllocations;
      counters.hostAllocations += context->backend.hostAllocations;
      // All retained allocations are freed with the retired context.
      counters.frees +=
          context->backend.deviceAllocations + context->backend.hostAllocations;
      context.reset();
    }
  }
#endif
  bool valid() const { return process == detail::currentProcessIdentity(); }
  Impl(size_t retained, size_t live, unsigned workers, unsigned streams,
       std::shared_ptr<ScratchGauge> gauge)
      : retainedLimit(retained), liveLimit(live), maxWorkers(workers),
        maxStreams(streams), gauge(std::move(gauge)) {}
  std::optional<TransferError> finishPending() {
    if (auto work = pending.lock()) {
      work->finishLocked(true);
      return work->outcome.error;
    }
    return std::nullopt;
  }
};

std::shared_ptr<Resources> Resources::Pool::create(const Slot &s) {
  return std::shared_ptr<Resources>(new Resources(
      std::make_shared<Impl>(s.retained, s.live, s.workers, s.streams, gauge)));
}

bool Completion::State::finishLocked(bool wait) {
  if (complete)
    return true;
#ifdef RELOC_ENABLE_CUDA
  auto &c = *owner->context;
  if (!wait && !c.backend.queryEvent(event) && !c.backend.failed())
    return false;
  c.backend.waitEvent(event);
  if (c.backend.failed())
    outcome.error = TransferError{"backend_failure", c.backend.error()};
  if (!outcome.error) {
    try {
      for (auto &finish : host)
        if (auto error = finish()) {
          outcome.error = error;
          break;
        }
    } catch (const std::exception &error) {
      outcome.error = TransferError{"backend_failure", error.what()};
    } catch (...) {
      outcome.error = fail("backend_failure", "host completion threw");
    }
  }
  ResourceStats after;
  c.backend.addMetrics(after);
  group->report.copyCalls = after.copyCalls - before.copyCalls;
  group->report.eventRecords = after.eventRecords - before.eventRecords;
  group->report.eventWaits = after.eventWaits - before.eventWaits;
  group->report.callerWaits = after.callerWaits - before.callerWaits;
  group->report.scratchPeakBytes = c.backend.requestPeak();
  outcome.completion = TransferCompletion::Complete;
  if (outcome.error && c.backend.quiesce() == QueueCompletion::Unknown) {
    auto &s = owner->counters;
    c.backend.snapshot(s);
    s.deviceAllocations += c.backend.deviceAllocations;
    s.hostAllocations += c.backend.hostAllocations;
    s.frees += c.backend.frees;
    s.backgroundWorkers = c.threads - 1;
    s.streams = c.backend.numQueues();
    s.quarantined = true;
    detail::quarantine(std::move(owner->context));
    outcome = {fail("completion_unknown",
                    "asynchronous group and its owners were quarantined"),
               TransferCompletion::Unknown};
  } else {
    c.owners.reset(); // State retains the token outside the resource mutex.
    if (outcome.error)
      owner->retire();
    else {
      c.backend.finish();
      if (c.backend.failed()) {
        outcome.error = TransferError{"backend_failure", c.backend.error()};
        owner->retire();
      }
    }
  }
  if (!outcome.error)
    for (auto &report : group->reports)
      report.executed = true;
  else
    group->failed = true;
  host.clear();
  complete = true;
  group->pending->store(false);
  owner->pending.reset();
#else
  (void)wait;
  outcome = {fail("backend_failure", "asynchronous groups require CUDA")};
  complete = true;
#endif
  return true;
}

Completion::Completion(std::shared_ptr<State> state)
    : state_(std::move(state)) {
  if (!state_)
    throw std::invalid_argument("completion state is required");
}
Completion::~Completion() {
  if (!state_->owner->valid()) {
    (void)new std::shared_ptr<State>(std::move(state_));
    return; // no inherited mutex/CUDA cleanup
  }
  (void)wait();
}
TransferOutcome Completion::wait() {
  if (!state_->owner->valid())
    return {fail("process_mismatch", "completion belongs to another process")};
  if (GatherPool::inCallback())
    return {fail("reentrant_call", "cannot wait from a gather callback")};
  std::shared_ptr<void> lease;
  TransferOutcome outcome;
  {
    std::lock_guard<std::mutex> lock(state_->owner->mu);
    state_->finishLocked(true);
    lease = std::move(state_->lease);
    outcome = state_->outcome;
  }
  return outcome;
}
std::variant<bool, TransferError> Completion::query() {
  if (!state_->owner->valid())
    return fail("process_mismatch", "completion belongs to another process");
  if (GatherPool::inCallback())
    return fail("reentrant_call", "cannot query from a gather callback");
  std::shared_ptr<void> lease;
  std::variant<bool, TransferError> result;
  {
    std::lock_guard<std::mutex> lock(state_->owner->mu);
    bool done = state_->finishLocked(false);
    if (done)
      lease = std::move(state_->lease);
    result = state_->outcome.error
                 ? std::variant<bool, TransferError>(*state_->outcome.error)
                 : std::variant<bool, TransferError>(done);
  }
  return result;
}
std::optional<TransferError> Completion::waitStream(const void *consumer) {
  if (!state_->owner->valid())
    return fail("process_mismatch", "completion belongs to another process");
  if (GatherPool::inCallback())
    return fail("reentrant_call", "cannot order from a gather callback");
  std::lock_guard<std::mutex> lock(state_->owner->mu);
  if (state_->hostResult)
    return fail("host_completion_required", "D2H outputs require a host wait");
  if (state_->complete)
    return state_->outcome.error;
#ifdef RELOC_ENABLE_CUDA
  auto &backend = state_->owner->context->backend;
  if (!backend.waitExternal(state_->event, consumer))
    return TransferError{"backend_failure", backend.error()};
#endif
  return std::nullopt;
}

Resources::Resources(size_t retained, size_t live, unsigned workers,
                     unsigned streams, unsigned contexts, unsigned perDevice,
                     std::optional<uint64_t> timeout)
    : pool_(std::make_shared<Pool>(retained, live, workers, streams, contexts,
                                   perDevice, timeout)) {}
Resources::Resources(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
Resources::~Resources() {
  if (pool_) {
    if (!pool_->valid())
      (void)new std::shared_ptr<Pool>(std::move(pool_));
    return;
  }
  if (!impl_->valid())
    (void)new std::shared_ptr<Impl>(std::move(impl_)); // no inherited cleanup
}
ResourceStats Resources::stats() const {
  if (pool_)
    return pool_->stats();
  if (!impl_->valid()) {
    ResourceStats s;
    s.processValid = false;
    return s;
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto s = impl_->counters;
#ifdef RELOC_ENABLE_CUDA
  if (impl_->context) {
    const auto &c = *impl_->context;
    c.backend.snapshot(s);
    s.deviceAllocations += c.backend.deviceAllocations;
    s.hostAllocations += c.backend.hostAllocations;
    s.frees += c.backend.frees;
    s.backgroundWorkers = c.threads - 1;
    s.streams = c.backend.numQueues();
  }
#endif
  return s;
}
std::optional<TransferError> Resources::clear() {
  if (pool_)
    return pool_->drain(false);
  if (!impl_->valid())
    return fail("process_mismatch",
                "typed resources belong to another process");
  if (GatherPool::inCallback())
    return fail("reentrant_call", "cannot clear from a gather callback");
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->counters.quarantined)
    return fail("completion_unknown", "typed resources quarantined");
  if (impl_->counters.closed)
    return fail("resources_closed", "typed resources closed");
  if (auto error = impl_->finishPending())
    return error;
#ifdef RELOC_ENABLE_CUDA
  impl_->retire();
#endif
  return std::nullopt;
}
std::optional<TransferError> Resources::close() {
  if (pool_)
    return pool_->drain(true);
  if (!impl_->valid())
    return fail("process_mismatch",
                "typed resources belong to another process");
  if (GatherPool::inCallback())
    return fail("reentrant_call", "cannot close from a gather callback");
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->counters.closed = true;
  if (impl_->counters.quarantined)
    return fail("completion_unknown", "typed resources quarantined");
  if (auto error = impl_->finishPending())
    return error;
#ifdef RELOC_ENABLE_CUDA
  impl_->retire();
#endif
  return std::nullopt;
}
TransferOutcome Resources::execute(DispatchRequest &request, int device,
                                   int streams, const TransferOptions &options,
                                   std::shared_ptr<void> owners) {
  return executeImpl(&request, nullptr, device, streams, options,
                     std::move(owners));
}
TransferOutcome Resources::execute(GroupRequest &group,
                                   const TransferOptions &options,
                                   std::shared_ptr<void> owners) {
  if (!options.maxScratchBytes)
    return {
        fail("invalid_options", "group scratch byte limit must be positive")};
  if (group.device < 0)
    return {fail("backend_mismatch", "groups require a CUDA device")};
  auto outcome =
      executeImpl(nullptr, &group, group.device, 1, options, std::move(owners));
  if (outcome.error)
    group.failed = true;
  return outcome;
}
TransferOutcome
Resources::executeImpl(DispatchRequest *request, GroupRequest *group,
                       int device, int streams, const TransferOptions &options,
                       std::shared_ptr<void> owners,
                       std::shared_ptr<Completion::State> pending) {
  if (options.autoIndexedH2D &&
      (!request || !request->program.indexedSourceRows ||
       request->direction != TransferDirection::HostToDevice ||
       !options.directDenseUpload))
    return {
        fail("invalid_options",
             "automatic scheduling requires a direct blocking indexed upload")};
  if (pool_) {
    if (!owners)
      return {fail("invalid_options",
                   "typed execution needs strong buffer owners")};
    if (request ? request->consumed : group->consumed)
      return {fail("already_executed", "typed request already executed")};
    auto acquired = pool_->acquire(
        {device, streams, resourceThreads(request, group, options),
         options.gather ? unsigned(options.gather->threadCount() - 1) : 0,
         detail::currentCpuAffinity()});
    if (auto *error = std::get_if<TransferError>(&acquired))
      return {*error};
    const auto &lease = std::get<std::shared_ptr<Pool::Lease>>(acquired);
    return lease->resources->executeImpl(request, group, device, streams,
                                         options, std::move(owners));
  }
  if (!impl_->valid())
    return {
        fail("process_mismatch", "typed resources belong to another process")};
  if (GatherPool::inCallback())
    return {fail("reentrant_call", "cannot dispatch from a gather callback")};
  if (!owners)
    return {
        fail("invalid_options", "typed execution needs strong buffer owners")};
  const unsigned threads = resourceThreads(request, group, options);
  if (threads - 1 > impl_->maxWorkers || streams < 1 ||
      unsigned(streams) > impl_->maxStreams)
    return {fail("resource_limit", "typed stream/worker limit exceeded")};
  auto affinity = detail::currentCpuAffinity();
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (auto error = impl_->finishPending())
    return {*error};
  if (request ? request->consumed : group->consumed)
    return {fail("already_executed", "typed request already executed")};
  auto &s = impl_->counters;
  if (s.quarantined)
    return {fail("completion_unknown", "typed resources quarantined")};
  if (s.closed)
    return {fail("resources_closed", "typed resources closed")};
  ++s.requests;
#ifdef RELOC_ENABLE_CUDA
  if (impl_->context && (impl_->context->backend.device() != device ||
                         impl_->context->backend.numQueues() != streams ||
                         impl_->context->threads != threads ||
                         impl_->context->affinity != affinity))
    impl_->retire();
  if (!impl_->context) {
    impl_->context = std::make_unique<Context>(
        streams, device, impl_->retainedLimit, impl_->liveLimit, threads,
        std::move(affinity), impl_->gauge);
    ++s.contexts;
  } else
    ++s.hits;
  auto &c = *impl_->context;
  c.owners = std::move(owners);
  auto execution = options;
  if (!execution.gather)
    execution.gather = c.workers.get();
  c.backend.begin(execution);
  TransferOutcome out;
  ResourceStats before;
  c.backend.addMetrics(before);
  if (pending)
    pending->before = before;
  try {
    if ((options.reportIndexedSchedules || options.autoIndexedH2D) && request &&
        request->program.indexedSourceRows &&
        request->direction == TransferDirection::HostToDevice &&
        options.directDenseUpload)
      c.backend.planSchedules(*request, execution);
    out.error =
        request
            ? executeDispatch(*request, c.backend, execution)
            : group_detail::executeGroup(*group, c.backend, execution,
                                         pending ? &pending->host : nullptr);
    if (pending && !out.error) {
      pending->event = c.backend.recordEvent(0);
      if (!pending->event || c.backend.failed())
        out.error = TransferError{"backend_failure", c.backend.error()};
    }
  } catch (const std::exception &e) {
    out.error = TransferError{"backend_failure", e.what()};
  } catch (...) {
    out.error = fail("backend_failure", "typed dispatch threw");
  }
  if (group) {
    ResourceStats after;
    c.backend.addMetrics(after);
    group->report.copyCalls = after.copyCalls - before.copyCalls;
    group->report.eventRecords = after.eventRecords - before.eventRecords;
    group->report.eventWaits = after.eventWaits - before.eventWaits;
    group->report.callerWaits = after.callerWaits - before.callerWaits;
    group->report.scratchPeakBytes = c.backend.requestPeak();
  }
  // Error quarantine must not keep a pointer into the caller's request report.
  c.backend.endReporting();
  if (pending && !out.error) {
    pending->complete = false;
    impl_->pending = pending;
    return {std::nullopt, TransferCompletion::Pending};
  }
  // Healthy dispatch waits for each submitted copy/kernel. Errors and throwing
  // helpers require an independent completion proof before freeing anything.
  if (out.error && c.backend.quiesce() == QueueCompletion::Unknown) {
    out.completion = TransferCompletion::Unknown;
    c.backend.snapshot(s);
    s.deviceAllocations += c.backend.deviceAllocations;
    s.hostAllocations += c.backend.hostAllocations;
    s.frees += c.backend.frees;
    s.backgroundWorkers = c.threads - 1;
    s.streams = streams;
    s.quarantined = true;
    detail::quarantine(std::move(impl_->context));
    out.error = fail("completion_unknown",
                     "typed dispatch and its owners were quarantined");
    return out;
  }
  out.completion = (request ? request->consumed : group->consumed)
                       ? TransferCompletion::Complete
                       : TransferCompletion::NotLaunched;
  c.owners.reset();
  if (out.error)
    impl_->retire();
  else {
    c.backend.finish();
    if (request && request->report.indexedDecision)
      c.backend.recordSchedule(*request->report.indexedDecision, before);
    if (c.backend.failed()) {
      out.error = TransferError{"backend_failure", c.backend.error()};
      impl_->retire();
    }
  }
  return out;
#else
  (void)device;
  return {fail("backend_failure", "typed CUDA resources require a CUDA build")};
#endif
}

std::variant<std::shared_ptr<Completion>, TransferError>
Resources::submit(GroupRequest &group, const TransferOptions &options,
                  std::shared_ptr<void> owners) {
  if (!options.maxScratchBytes || group.device < 0)
    return fail(
        "invalid_options",
        "asynchronous groups require CUDA and a positive scratch limit");
  if (pool_) {
    if (!owners)
      return fail("invalid_options",
                  "typed execution needs strong buffer owners");
    if (group.consumed)
      return fail("already_executed", "typed request already executed");
    auto acquired = pool_->acquire(
        {group.device, 1, resourceThreads(nullptr, &group, options),
         options.gather ? unsigned(options.gather->threadCount() - 1) : 0,
         detail::currentCpuAffinity()});
    if (auto *error = std::get_if<TransferError>(&acquired))
      return *error;
    const auto &lease = std::get<std::shared_ptr<Pool::Lease>>(acquired);
    auto result = lease->resources->submit(group, options, std::move(owners));
    if (auto *completion = std::get_if<std::shared_ptr<Completion>>(&result)) {
      (*completion)->state_->lease = lease;
      pool_->submitted(*lease, *completion);
    }
    return result;
  }
  auto state = std::make_shared<Completion::State>();
  state->owner = impl_;
  state->owners = owners;
  state->group = &group;
  state->hostResult =
      std::any_of(group.items.begin(), group.items.end(), [](const auto &item) {
        return std::visit(
            [](const auto &r) {
              return r.direction == TransferDirection::DeviceToHost;
            },
            item);
      });
  // Construct the handle before any launch, so allocation failure cannot leave
  // work pending without a completion owner. It becomes live only on success.
  state->complete = true;
  auto completion = std::make_shared<Completion>(state);
  group.pending->store(true);
  TransferOutcome outcome;
  try {
    outcome = executeImpl(nullptr, &group, group.device, 1, options,
                          std::move(owners), state);
  } catch (...) {
    group.failed = true;
    group.pending->store(false);
    throw;
  }
  if (outcome.error) {
    group.failed = true;
    group.pending->store(false);
    return *outcome.error;
  }
  return completion;
}
} // namespace reloc::dispatch
