//===- CudaBackend.cu - CopyBackend over the CUDA Runtime API -------------===//

#ifdef RELOC_ENABLE_CUDA

#include "../src/TransferInternal.h"
#include "reloc/CudaBackend.h"
#include "reloc/Window.h"

#include <cstdlib>
#include <cuda_runtime.h>

namespace reloc {
namespace {

cudaStream_t asStream(void *p) { return static_cast<cudaStream_t>(p); }
cudaEvent_t asEvent(void *p) { return static_cast<cudaEvent_t>(p); }

// Select the backend's device for the enclosing scope and restore the
// caller's device afterwards. `status` keeps the first failing selection
// call so the constructor can record an invalid ordinal instead of silently
// creating resources on the caller's device. Destructors must not fail
// loudly, so the restore status is deliberately ignored.
struct DeviceScope {
  int previous = -1;
  bool switched = false;
  cudaError_t status = cudaSuccess;
  explicit DeviceScope(int device) {
    if (device < 0)
      return;
    status = cudaGetDevice(&previous);
    if (status != cudaSuccess || previous == device)
      return;
    status = cudaSetDevice(device);
    if (status == cudaSuccess)
      switched = true;
  }
  ~DeviceScope() {
    if (switched)
      (void)cudaSetDevice(previous);
  }
};

} // namespace

bool CudaBackend::check(int status, const char *what) {
  if (status == static_cast<int>(cudaSuccess))
    return true;
  std::lock_guard<std::mutex> lock(errorMutex_);
  if (!hasError_.load(std::memory_order_relaxed)) {
    error_ = std::string(what) + ": " +
             cudaGetErrorString(static_cast<cudaError_t>(status));
    hasError_.store(true, std::memory_order_release);
  }
  return false;
}

CudaBackend::CudaBackend(int numStreams, int device, bool pinnedStaging)
    : pinnedStaging_(pinnedStaging) {
  if (numStreams < 1)
    numStreams = 1;
  if (device < 0) {
    int current = 0;
    if (check(cudaGetDevice(&current), "cudaGetDevice"))
      device = current;
  }
  device_ = device;
  DeviceScope scope(device_);
  if (!check(static_cast<int>(scope.status), "cudaSetDevice")) {
    streams_.push_back(nullptr); // keep numQueues() >= 1; failed() is set
    return;
  }
  streams_.reserve(numStreams);
  for (int i = 0; i < numStreams; ++i) {
    cudaStream_t s = nullptr;
    if (!check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags"))
      break;
    streams_.push_back(s);
  }
  if (streams_.empty())
    streams_.push_back(nullptr); // keep numQueues() >= 1; failed() is set
}

CudaBackend::~CudaBackend() {
  DeviceScope scope(device_);
  for (auto &kv : events_)
    (void)cudaEventDestroy(asEvent(kv.second));
  for (void *s : streams_)
    if (s != nullptr)
      (void)cudaStreamDestroy(asStream(s));
}

void *CudaBackend::allocStaging(size_t bytes) {
  if (!pinnedStaging_) {
    void *p = std::malloc(bytes);
    if (!p && error_.empty())
      error_ = "pageable staging allocation failed";
    return p;
  }
  DeviceScope scope(device_);
  void *p = nullptr;
  if (!check(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), "cudaHostAlloc"))
    return nullptr;
  return p;
}

void CudaBackend::freeStaging(void *p) {
  if (!pinnedStaging_) {
    std::free(p);
    return;
  }
  if (p == nullptr)
    return;
  DeviceScope scope(device_);
  check(cudaFreeHost(p), "cudaFreeHost");
}

void CudaBackend::copyAsync(int queue, void *dst, const void *src, size_t bytes,
                            CopyDir dir) {
  if (failed())
    return; // never enqueue after a failure; the caller sees error()
  DeviceScope scope(device_);
  check(cudaMemcpyAsync(dst, src, bytes,
                        dir == CopyDir::HostToDevice ? cudaMemcpyHostToDevice
                                                     : cudaMemcpyDeviceToHost,
                        asStream(streams_[queue])),
        "cudaMemcpyAsync");
}

EventHandle CudaBackend::recordEvent(int queue) {
  if (failed())
    return 0;
  DeviceScope scope(device_);
  cudaEvent_t e = nullptr;
  if (!check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
             "cudaEventCreateWithFlags"))
    return 0;
  if (!check(cudaEventRecord(e, asStream(streams_[queue])),
             "cudaEventRecord")) {
    (void)cudaEventDestroy(e);
    return 0;
  }
  EventHandle h = nextEvent_++;
  events_[h] = e;
  return h;
}

void CudaBackend::waitEvent(EventHandle ev) {
  if (ev == 0)
    return;
  auto it = events_.find(ev);
  if (it == events_.end())
    return;
  DeviceScope scope(device_);
  check(cudaEventSynchronize(asEvent(it->second)), "cudaEventSynchronize");
  check(cudaEventDestroy(asEvent(it->second)), "cudaEventDestroy");
  events_.erase(it);
}

bool CudaBackend::queryEvent(EventHandle ev) {
  if (ev == 0)
    return true;
  auto it = events_.find(ev);
  if (it == events_.end())
    return true;
  DeviceScope scope(device_);
  cudaError_t status = cudaEventQuery(asEvent(it->second));
  if (status == cudaSuccess)
    return true;
  if (status != cudaErrorNotReady)
    check(status, "cudaEventQuery"); // a real failure, distinct from not-ready
  return false;
}

QueueCompletion CudaBackend::quiesce() {
  // No failed() early return: an error (including failed event recording)
  // may have been observed after a copy or kernel was already enqueued.
  DeviceScope scope(device_);
  if (!check(static_cast<int>(scope.status), "cudaSetDevice(quiesce)"))
    return QueueCompletion::Unknown;
  bool complete = true;
  for (void *s : streams_) {
    // Null is a construction-failure placeholder, not an owned default stream.
    // Never short-circuit later streams when an earlier synchronization fails.
    if (s && !check(cudaStreamSynchronize(asStream(s)),
                    "cudaStreamSynchronize(quiesce)"))
      complete = false;
  }
  return complete ? QueueCompletion::Complete : QueueCompletion::Unknown;
}

bool CudaBackend::waitStream(const void *externalStream) {
  if (failed())
    return false;
  DeviceScope scope(device_);
  // Record the producer's progress on the caller's stream, then make every
  // private queue wait for it before any copy that touches shared storage.
  cudaEvent_t e = nullptr;
  if (!check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
             "cudaEventCreateWithFlags(producer)"))
    return false;
  auto producer = static_cast<cudaStream_t>(const_cast<void *>(externalStream));
  bool ok = check(cudaEventRecord(e, producer), "cudaEventRecord(producer)");
  for (void *s : streams_)
    if (ok)
      ok = check(cudaStreamWaitEvent(asStream(s), e, 0), "cudaStreamWaitEvent");
  // The wait is enqueued; the event object may be destroyed immediately.
  (void)cudaEventDestroy(e);
  return ok;
}

bool CudaBackend::waitExternal(EventHandle event, const void *externalStream) {
  if (failed())
    return false;
  auto it = events_.find(event);
  if (it == events_.end())
    return check(cudaErrorInvalidResourceHandle, "consumer completion event");
  DeviceScope scope(device_);
  auto consumer = static_cast<cudaStream_t>(const_cast<void *>(externalStream));
  return check(cudaStreamWaitEvent(consumer, asEvent(it->second), 0),
               "cudaStreamWaitEvent(consumer)");
}

void *CudaBackend::allocDevice(size_t bytes) {
  DeviceScope scope(device_);
  void *p = nullptr;
  if (!check(cudaMalloc(&p, bytes), "cudaMalloc"))
    return nullptr;
  return p;
}

void CudaBackend::freeDevice(void *p) {
  if (p == nullptr)
    return;
  DeviceScope scope(device_);
  check(cudaFree(p), "cudaFree");
}

bool CudaBackend::recordLaunchStatus(const char *what) {
  DeviceScope scope(device_);
  return check(cudaGetLastError(), what);
}

CudaBackend::LaunchScope::LaunchScope(CudaBackend &backend)
    : backend_(backend) {
  if (!backend_.check(cudaGetDevice(&previous_), "cudaGetDevice(launch)"))
    return;
  if (previous_ != backend_.device_)
    switched_ = backend_.check(cudaSetDevice(backend_.device_),
                               "cudaSetDevice(launch)");
}

CudaBackend::LaunchScope::~LaunchScope() {
  if (switched_)
    backend_.check(cudaSetDevice(previous_), "cudaSetDevice(restore launch)");
}

bool cudaPointerDevice(const void *pointer, int &device, std::string &error) {
  cudaPointerAttributes attributes{};
  cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
  if (status != cudaSuccess) {
    (void)cudaGetLastError(); // clear the sticky error for the caller
    error =
        std::string("cudaPointerGetAttributes: ") + cudaGetErrorString(status);
    return false;
  }
  if (attributes.type != cudaMemoryTypeDevice &&
      attributes.type != cudaMemoryTypeManaged) {
    error = "pointer is not CUDA device memory";
    return false;
  }
  device = attributes.device;
  return true;
}

std::optional<std::string>
PlacementLayout::executeCuda(const std::vector<BufferView> &inputs,
                             const BufferView &output, void *stream,
                             std::shared_ptr<void> owners) const {
  DeviceScope scope(output.device);
  if (scope.status != cudaSuccess)
    return cudaGetErrorString(scope.status);
  int ordinal = -1;
  std::string error;
  if (!cudaPointerDevice(reinterpret_cast<void *>(output.base), ordinal, error))
    return error;
  if (ordinal != output.device || !owners)
    return "placement requires the destination device and strong owners";

  // Allocate retirement state before the first submission. Never release
  // host storage when the runtime cannot establish stream completion.
  struct Retained : detail::QuarantineNode {
    std::shared_ptr<void> token;
  };
  auto retained = std::make_unique<Retained>();
  retained->token = std::move(owners);
  cudaError_t status = cudaSuccess;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto [planes, rows, width] = regions[i];
    for (int64_t plane = 0; plane < planes; ++plane) {
      auto *dst = reinterpret_cast<void *>(output.base + prefixes[i] +
                                           plane * rowCount * rowPitch);
      auto *src =
          reinterpret_cast<const void *>(inputs[i].base + plane * rows * width);
      // One dense backing needs no pitch and can exceed the device's pitch
      // limit.
      if (rows == 1 && width == rowPitch)
        status = cudaMemcpyAsync(dst, src, width, cudaMemcpyHostToDevice,
                                 asStream(stream));
      else
        status = cudaMemcpy2DAsync(dst, rowPitch, src, width, width, rows,
                                   cudaMemcpyHostToDevice, asStream(stream));
      if (status != cudaSuccess)
        break;
    }
    if (status != cudaSuccess)
      break;
  }
  auto completion = cudaStreamSynchronize(asStream(stream));
  if (completion != cudaSuccess) {
    detail::quarantine(std::move(retained));
    return std::string("placement completion unknown: ") +
           cudaGetErrorString(completion);
  }
  if (status != cudaSuccess)
    return std::string("placement copy failed: ") + cudaGetErrorString(status);
  return std::nullopt;
}

bool cudaPointerIsPinnedHost(const void *pointer) {
  cudaPointerAttributes attributes{};
  cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attributes.type == cudaMemoryTypeHost;
}

} // namespace reloc

#endif // RELOC_ENABLE_CUDA
