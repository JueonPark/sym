//===- D2HCandidates.h - blocking byte download alternatives ---*- C++ -*-===//
#ifndef RELOC_D2HCANDIDATES_H
#define RELOC_D2HCANDIDATES_H

#include "reloc/Decode.h"
#include "reloc/Dispatch.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace reloc::costmodel {

/// Capabilities of the frontend's providers, independent of the device
/// on which this description is constructed (e.g. offline CPU replay).
struct D2HCapabilities {
  bool triton = false;
  bool pinned = true;
};

struct D2HPolicy {
  uint64_t maxDeviceBytes = 256ULL << 20;
  uint64_t maxPinnedBytes = 0;
  PinningPolicy pinning = PinningPolicy::Auto;
  uint64_t minPinnedBytes = 0;
  std::optional<uint32_t> forceCut;
  bool allowTriton = true;
};

enum class D2HMemory { Device, Pageable, Pinned };
enum class D2HPassKind { GPU, Download, CPU, HostCopy };

/// All buffers have the plan's shape and canonical dense strides. Uses
/// are inclusive pass indices, independent of allocator retention.
struct D2HBuffer {
  D2HMemory memory;
  D2HType type;
  uint32_t firstUse, lastUse;
};

/// The serial pass order is the dependency order. Compute passes cover
/// [begin, end) in D2HPlan::stages. Copies have begin == end. Equal buffer
/// indices denote in-place reuse, never a write to the caller's source.
struct D2HPass {
  D2HPassKind kind;
  uint32_t begin, end;
  uint32_t input, output;
};

/// Per-element traffic stays representable even when summing full passes
/// over the largest v5 shape would overflow. Link bytes are separate.
struct D2HWork {
  uint32_t gpuLaunches = 0, cpuPasses = 0;
  uint32_t gpuBytesPerElement = 0, cpuBytesPerElement = 0;
};

/// Immutable description of one complete blocking D2H on the current stream.
/// All alternatives share an owned snapshot of the decoded plan. The first
/// buffer is borrowed CUDA FP16, the last is fresh pageable UINT8. A rejected
/// row retains its full description and stable ID. No costs or tensor pointers.
struct D2HCandidate {
  static constexpr uint32_t revision = 1;
  static constexpr TransferDirection direction =
      TransferDirection::DeviceToHost;
  const std::shared_ptr<const D2HPlan> plan;
  const bool fused, pinned;
  const uint32_t cut;
  const D2HType wireType;
  const uint64_t wireBytes, deviceBytes, pinnedBytes;
  const std::vector<D2HBuffer> buffers;
  const std::vector<D2HPass> passes;
  const std::variant<dispatch::Implementation, dispatch::Exclusion>
      availability;

  D2HWork work() const;
  const char *provider() const { return fused ? "triton" : "torch"; }
  static const char *implementation(bool fused) {
    return fused ? "triton_pack" : "torch_stages";
  }
};

/// All 14 rows in compatibility order, including unavailable providers.
/// Eligibility grants no permission to execute without live input guards.
std::vector<D2HCandidate> describeD2H(const D2HPlan &plan,
                                      const D2HCapabilities &target,
                                      const D2HPolicy &policy);

} // namespace reloc::costmodel
#endif
