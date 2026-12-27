//===- D2HCandidates.cpp - feasibility before pricing ---------------------===//

#include "reloc/D2HCandidates.h"

#include <string>
#include <utility>

namespace reloc::costmodel {
namespace {

// Keep the first exclusion in the same order as the #400 diagnostics.
// Forcing a cut can only remove alternatives.
const char *exclude(const D2HCapabilities &target, const D2HPolicy &policy,
                    uint64_t elements, uint32_t cut, bool fused, bool pinned,
                    uint64_t scratch, uint64_t wire) {
  if (scratch > policy.maxDeviceBytes)
    return "device_scratch";
  if (scratch > INT64_MAX)
    return "device_size_overflow";
  if (pinned && wire > policy.maxPinnedBytes)
    return "pinned_budget";
  if ((pinned && policy.pinning == PinningPolicy::Pageable) ||
      (!pinned && policy.pinning == PinningPolicy::Pinned) ||
      (pinned && policy.pinning == PinningPolicy::Auto &&
       wire < policy.minPinnedBytes))
    return "pinning_policy";
  if (pinned && !target.pinned)
    return "pinning_unavailable";
  if (fused && (!policy.allowTriton || !target.triton))
    return "triton_unavailable";
  if (fused && elements > INT32_MAX)
    return "kernel_index_range";
  if (policy.forceCut && cut != *policy.forceCut)
    return "forced_other_cut";
  return nullptr;
}

D2HCandidate describe(const std::shared_ptr<const D2HPlan> &plan,
                      const D2HCapabilities &target, const D2HPolicy &policy,
                      uint32_t cut, bool fused, bool pinned) {
  std::vector<D2HBuffer> buffers{{D2HMemory::Device, D2HType::FP16, 0, 0}};
  std::vector<D2HPass> passes;
  auto append = [&](D2HPassKind kind, uint32_t begin, uint32_t end,
                    D2HMemory memory, D2HType type) {
    uint32_t index = passes.size();
    uint32_t input = buffers.size() - 1;
    buffers.back().lastUse = index;
    if (buffers.back().memory != memory || buffers.back().type != type)
      buffers.push_back({memory, type, index, index});
    uint32_t output = buffers.size() - 1;
    passes.push_back({kind, begin, end, input, output});
  };

  if (fused) {
    append(D2HPassKind::GPU, 0, cut, D2HMemory::Device,
           D2HPlan::stages.back().result);
  } else {
    for (uint32_t i = 0; i < cut; ++i)
      append(D2HPassKind::GPU, i, i + 1, D2HMemory::Device,
             D2HPlan::stages[i].result);
  }
  // v5 has at most two device temporaries. Both are live during the
  // unfused narrowing pass. The decoder bounds 4N, so 5N fits uint64_t.
  uint64_t scratch = 0;
  for (size_t i = 1; i < buffers.size(); ++i)
    scratch += plan->elements * static_cast<uint8_t>(buffers[i].type);
  D2HType type = buffers.back().type;
  uint64_t wire = plan->elements * static_cast<uint8_t>(type);
  append(D2HPassKind::Download, cut, cut,
         pinned ? D2HMemory::Pinned : D2HMemory::Pageable, type);
  for (uint32_t i = cut; i < D2HPlan::stages.size(); ++i) {
    D2HType result = D2HPlan::stages[i].result;
    // Clamp, scale and round reuse the widened host buffer, even when
    // the FP32 transfer went into pinned storage.
    auto memory = result == buffers.back().type ? buffers.back().memory
                                                : D2HMemory::Pageable;
    append(D2HPassKind::CPU, i, i + 1, memory, result);
  }
  if (buffers.back().memory == D2HMemory::Pinned)
    append(D2HPassKind::HostCopy, cut, cut, D2HMemory::Pageable, type);

  std::string id = D2HCandidate::implementation(fused);
  id += ".v" + std::to_string(D2HCandidate::revision) + "@" +
        std::to_string(cut) + (pinned ? "/pinned" : "/pageable");
  std::variant<dispatch::Implementation, dispatch::Exclusion> availability;
  if (auto *reason = exclude(target, policy, plan->elements, cut, fused, pinned,
                             scratch, wire))
    availability = dispatch::Exclusion{std::move(id), reason};
  else
    availability = dispatch::Implementation{std::move(id),
                                            cut,
                                            true,
                                            static_cast<int64_t>(wire),
                                            static_cast<int64_t>(scratch),
                                            {}};
  return {plan,
          fused,
          pinned,
          cut,
          type,
          wire,
          scratch,
          pinned ? wire : 0,
          std::move(buffers),
          std::move(passes),
          std::move(availability)};
}

} // namespace

D2HWork D2HCandidate::work() const {
  D2HWork result;
  for (const auto &pass : passes) {
    if (pass.kind == D2HPassKind::Download)
      continue;
    uint32_t traffic = static_cast<uint8_t>(buffers[pass.input].type) +
                       static_cast<uint8_t>(buffers[pass.output].type);
    if (pass.kind == D2HPassKind::GPU) {
      ++result.gpuLaunches;
      result.gpuBytesPerElement += traffic;
    } else {
      if (pass.kind == D2HPassKind::CPU)
        ++result.cpuPasses;
      result.cpuBytesPerElement += traffic;
    }
  }
  return result;
}

std::vector<D2HCandidate> describeD2H(const D2HPlan &plan,
                                      const D2HCapabilities &target,
                                      const D2HPolicy &policy) {
  std::vector<D2HCandidate> rows;
  auto snapshot = std::make_shared<const D2HPlan>(plan);
  rows.reserve(2 * (D2HPlan::cuts.size() + 1));
  for (uint32_t cut : D2HPlan::cuts) {
    for (bool pinned : {false, true})
      rows.push_back(describe(snapshot, target, policy, cut, false, pinned));
  }
  for (bool pinned : {false, true})
    rows.push_back(
        describe(snapshot, target, policy, D2HPlan::cuts.back(), true, pinned));
  return rows;
}

} // namespace reloc::costmodel
