//===- CudaBackend.h - CopyBackend over the CUDA Runtime API ----*- C++ -*-===//
//
// Pinned or pageable staging, cudaMemcpyAsync on non-blocking streams, and
// cudaEvent completion. Compiled only when RELOC_ENABLE_CUDA; its tests run
// locally on the desktop GPU, never in CI. CUDA handles are erased to void* so
// this header pulls in no CUDA headers (keeps the MLIR-free include scan and
// non-CUDA translation units clean). Every CUDA call's status is checked and
// the first failure is recorded in the sticky error state (R2, issue #146);
// resources are created and used under the backend's device.
//
//===----------------------------------------------------------------------===//

#ifndef RELOC_CUDABACKEND_H
#define RELOC_CUDABACKEND_H

#ifdef RELOC_ENABLE_CUDA

#include "reloc/Backend.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace reloc {

struct AsyncH2DPlan;
struct BufferView;

/// An upload on the caller stream. Destruction drains an outstanding copy.
/// The caller must allocate the output on this stream or keep it alive
/// through completion. A failed completion proof quarantines the source.
class PendingUpload {
public:
  PendingUpload(const AsyncH2DPlan &plan, const BufferView &source,
                const BufferView &destination, void *stream,
                std::shared_ptr<void> sourceOwner);
  ~PendingUpload();
  PendingUpload(const PendingUpload &) = delete;
  PendingUpload &operator=(const PendingUpload &) = delete;

  bool done();
  void wait();

private:
  struct State;
  std::unique_ptr<State> state_;
};

class CudaBackend : public CopyBackend {
public:
  /// `device` < 0 uses the current device at construction and pins it.
  explicit CudaBackend(int numStreams = 2, int device = -1,
                       bool pinnedStaging = true);
  ~CudaBackend() override;

  CudaBackend(const CudaBackend &) = delete;
  CudaBackend &operator=(const CudaBackend &) = delete;

  void *allocStaging(size_t bytes) override;
  void freeStaging(void *p) override;
  int numQueues() const override { return static_cast<int>(streams_.size()); }
  void copyAsync(int queue, void *dst, const void *src, size_t bytes,
                 CopyDir dir) override;
  EventHandle recordEvent(int queue) override;
  void waitEvent(EventHandle ev) override;
  bool queryEvent(EventHandle ev) override;
  QueueCompletion quiesce() override;
  bool waitStream(const void *externalStream) override;
  /// Enqueue an external consumer's wait for an existing owned event.
  bool waitExternal(EventHandle event, const void *externalStream);
  bool failed() const override {
    return hasError_.load(std::memory_order_acquire);
  }
  const std::string &error() const override { return error_; }
  int device() const override { return device_; }

  /// R3 (issue #147): typed dispatch launches kernels on this backend's
  /// queues and needs device scratch. The raw cudaStream_t of `queue`,
  /// erased to void* (the CudaKernels.h convention).
  void *stream(int queue) const { return streams_[static_cast<size_t>(queue)]; }
  /// Device memory on this backend's device; nullptr on failure (recorded).
  virtual void *allocDevice(size_t bytes);
  virtual void freeDevice(void *p);
  /// Record a pending launch error (cudaGetLastError) under `what`; true
  /// when none is pending.
  bool recordLaunchStatus(const char *what);

  /// Kernel launches use the calling thread's current device, unlike the
  /// individually guarded allocation/copy methods. Restore it on every exit.
  class LaunchScope {
  public:
    explicit LaunchScope(CudaBackend &backend);
    ~LaunchScope();
    LaunchScope(const LaunchScope &) = delete;
    LaunchScope &operator=(const LaunchScope &) = delete;

  private:
    CudaBackend &backend_;
    int previous_ = -1;
    bool switched_ = false;
  };

private:
  /// Record the first failing status; returns true when `status` is success.
  bool check(int status, const char *what);

  std::vector<void *> streams_;                    // cudaStream_t erased
  std::unordered_map<EventHandle, void *> events_; // handle -> cudaEvent_t
  uint64_t nextEvent_ = 1;
  int device_ = -1;
  std::string error_; // written once, under errorMutex_, before hasError_
  std::atomic<bool> hasError_{false};
  mutable std::mutex errorMutex_;
  bool pinnedStaging_ = true;
};

/// Resolve the CUDA device that owns `pointer` (cudaPointerGetAttributes).
/// Returns false with `error` set for host or unknown memory, so callers can
/// prove a declared device ordinal instead of trusting raw addresses.
bool cudaPointerDevice(const void *pointer, int &device, std::string &error);

/// True iff `pointer` is page-locked host memory the CUDA driver knows about
/// (cudaHostAlloc / cudaHostRegister), i.e. an asynchronous copy may target
/// it directly. False for pageable, device and unknown memory.
bool cudaPointerIsPinnedHost(const void *pointer);

} // namespace reloc

#endif // RELOC_ENABLE_CUDA
#endif // RELOC_CUDABACKEND_H
