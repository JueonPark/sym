//===- CudaBackend.cu - CopyBackend over the CUDA Runtime API -------------===//

#ifdef RELOC_ENABLE_CUDA

#include "../src/TransferInternal.h"
#include "reloc/CudaBackend.h"
#include "reloc/Window.h"

#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>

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

struct PendingUpload::State : detail::QuarantineNode {
  cudaEvent_t event = nullptr;
  std::shared_ptr<void> sourceOwner;

  ~State() override {
    if (event)
      (void)cudaEventDestroy(event);
  }
};

PendingUpload::PendingUpload(const AsyncH2DPlan &plan, const BufferView &source,
                             const BufferView &destination, void *stream,
                             std::shared_ptr<void> sourceOwner) {
  if (!sourceOwner || source.kind != MemoryKind::Host ||
      destination.kind != MemoryKind::Cuda ||
      (plan.type.bitwidth != 8 && plan.type.bitwidth != 16 &&
       plan.type.bitwidth != 32) ||
      plan.bytes <= 0)
    throw std::invalid_argument("invalid async H2D binding");
  for (const auto *view : {&source, &destination}) {
    auto span = viewSpanBytes(*view, "async H2D");
    if (auto *error = std::get_if<TransferError>(&span))
      throw std::invalid_argument(error->message);
    if (view->offsetBytes || view->extents != plan.shape ||
        view->elementSize != plan.type.bitwidth / 8 ||
        std::get<size_t>(span) != static_cast<size_t>(plan.bytes))
      throw std::invalid_argument("async H2D plan mismatch");
    size_t stride = 1;
    for (size_t i = plan.shape.size(); i-- > 0;) {
      if (static_cast<size_t>(view->strides[i]) != stride)
        throw std::invalid_argument("async H2D requires dense storage");
      stride *= plan.shape[i];
    }
  }

  DeviceScope scope(destination.device);
  if (scope.status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(scope.status));
  int ordinal = -1;
  std::string error;
  auto *src = reinterpret_cast<const void *>(source.base);
  auto *dst = reinterpret_cast<void *>(destination.base);
  if (!cudaPointerIsPinnedHost(src) ||
      !cudaPointerDevice(dst, ordinal, error) || ordinal != destination.device)
    throw std::invalid_argument(
        "expected a pinned source and matching CUDA device");
  cudaStreamCaptureStatus capture;
  auto status = cudaStreamIsCapturing(asStream(stream), &capture);
  if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error("async H2D needs an uncaptured caller stream");

  // No CPU read or auxiliary queue. A preceding producer on this stream
  // finishes before DMA, and downstream consumers follow it in FIFO order.
  state_ = std::make_unique<State>();
  state_->sourceOwner = std::move(sourceOwner);
  status = cudaEventCreateWithFlags(&state_->event, cudaEventDisableTiming);
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
  status = cudaMemcpyAsync(dst, src, plan.bytes, cudaMemcpyHostToDevice,
                           asStream(stream));
  if (status == cudaSuccess)
    status = cudaEventRecord(state_->event, asStream(stream));
  if (status != cudaSuccess) {
    if (cudaStreamSynchronize(asStream(stream)) != cudaSuccess)
      detail::quarantine(std::move(state_));
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

PendingUpload::~PendingUpload() {
  if (state_ && cudaEventSynchronize(state_->event) != cudaSuccess)
    detail::quarantine(std::move(state_));
}

bool PendingUpload::done() {
  if (!state_)
    return true;
  auto status = cudaEventQuery(state_->event);
  if (status == cudaErrorNotReady)
    return false;
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
  state_.reset();
  return true;
}

void PendingUpload::wait() {
  if (state_) {
    auto status = cudaEventSynchronize(state_->event);
    if (status != cudaSuccess) {
      detail::quarantine(std::move(state_));
      throw std::runtime_error(cudaGetErrorString(status));
    }
    state_.reset();
  }
}

// A null source denotes an initialization box. Device slice strides are
// explicit for 3D uploads. The host source always packs its planes densely.
static cudaError_t submitBox(const PlacementLayout::Box &box, uintptr_t base,
                             const void *src, cudaStream_t stream) {
  auto *dst = reinterpret_cast<void *>(base + box.offset);
  if (box.planes > 1) {
    auto target = make_cudaPitchedPtr(dst, box.pitch, box.pitch, box.planeRows);
    auto extent = make_cudaExtent(box.width, box.rows, box.planes);
    if (!src)
      return cudaMemset3DAsync(target, 0, extent, stream);
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<void *>(src), box.width,
                                      box.width, box.rows);
    copy.dstPtr = target;
    copy.extent = extent;
    copy.kind = cudaMemcpyHostToDevice;
    return cudaMemcpy3DAsync(&copy, stream);
  }
  if (box.rows > 1) {
    if (!src)
      return cudaMemset2DAsync(dst, box.pitch, 0, box.width, box.rows, stream);
    return cudaMemcpy2DAsync(dst, box.pitch, src, box.width, box.width,
                             box.rows, cudaMemcpyHostToDevice, stream);
  }
  if (!src)
    return cudaMemsetAsync(dst, 0, box.width, stream);
  return cudaMemcpyAsync(dst, src, box.width, cudaMemcpyHostToDevice, stream);
}

std::optional<std::string>
PlacementLayout::executeCuda(const uintptr_t *inputs, uintptr_t output,
                             int device, void *stream,
                             std::shared_ptr<void> owners) const {
  DeviceScope scope(device);
  if (scope.status != cudaSuccess)
    return cudaGetErrorString(scope.status);
  int ordinal = -1;
  std::string error;
  if (!cudaPointerDevice(reinterpret_cast<void *>(output), ordinal, error))
    return error;
  if (ordinal != device || !owners)
    return "placement requires the destination device and strong owners";
  if (stack) {
    // All source pitches are at most the destination pitch. Reject
    // unsupported geometry and graph capture before touching the output.
    int limit = 0;
    auto status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxPitch, ordinal);
    if (status != cudaSuccess)
      return cudaGetErrorString(status);
    if (stack->uploads.empty() && rowPitch > limit)
      return "padded stack exceeds the device pitch limit";
    for (const auto *boxes : {&stack->fills, &stack->uploads})
      for (const auto &box : *boxes)
        if ((box.rows > 1 || box.planes > 1) && box.pitch > limit)
          return "padded stack rectangle exceeds the device pitch limit";
#if CUDART_VERSION >= 13000
    // Torch obtains the current stream by destination ordinal. Check the
    // raw handle too on toolkits exposing its owning device.
    int streamDevice = -1;
    status = cudaStreamGetDevice(asStream(stream), &streamDevice);
    if (status != cudaSuccess || streamDevice != ordinal)
      return "placement stream belongs to a different device";
#endif
    cudaStreamCaptureStatus capture;
    status = cudaStreamIsCapturing(asStream(stream), &capture);
    if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone)
      return "padded stack needs an uncaptured caller stream";
  }

  // Allocate retirement state before the first submission. Never release
  // host storage when the runtime cannot establish stream completion.
  struct Retained : detail::QuarantineNode {
    std::shared_ptr<void> token;
  };
  auto retained = std::make_unique<Retained>();
  retained->token = std::move(owners);
  cudaError_t status = cudaSuccess;
  if (stack) {
    for (const auto &box : stack->fills) {
      status = submitBox(box, output, nullptr, asStream(stream));
      if (status != cudaSuccess)
        break;
    }
  }
  for (size_t i = 0; i < sources.size() && status == cudaSuccess; ++i) {
    if (stack && !stack->uploads.empty()) {
      status = submitBox(stack->uploads[i], output,
                         reinterpret_cast<const void *>(inputs[i]),
                         asStream(stream));
      continue;
    }
    auto [planes, rows, width] = regions[i];
    for (int64_t plane = 0; plane < planes; ++plane) {
      auto *dst = reinterpret_cast<void *>(output + prefixes[i] +
                                           plane * rowCount * rowPitch);
      auto *src =
          reinterpret_cast<const void *>(inputs[i] + plane * rows * width);
      // One dense backing needs no pitch and can exceed the device's pitch
      // limit.
      if (!stack && rows == 1 && width == rowPitch)
        status = cudaMemcpyAsync(dst, src, width, cudaMemcpyHostToDevice,
                                 asStream(stream));
      else
        status = cudaMemcpy2DAsync(dst, rowPitch, src, width, width, rows,
                                   cudaMemcpyHostToDevice, asStream(stream));
      if (status != cudaSuccess)
        break;
    }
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
