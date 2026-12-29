// Per-request indexed CPU producer and upload costs, in microseconds.
#include "IndexedSchedule.h"
#include <cmath>
#include <limits>

namespace reloc::dispatch {
namespace {
// Rates apply to output wire bytes including the fused producer. The defaults
// are explicit priors for ranking when the caller lacks matching measurements.
struct Rates {
  double produce, transfer, submit, dispatch;
  unsigned measured = 0;
};

Rates ratesFor(const costmodel::CostModel *model, size_t threads, bool pinned) {
  Rates r{double(std::min<size_t>(8, threads)), pinned ? 20.0 : 10.0, 5.0,
          threads > 1 ? 35.0 : 0.0};
  if (!model)
    return r;
  const std::string kind = pinned ? "indexed.pinned." : "indexed.pageable.";
  const auto cpu = kind + "t" + std::to_string(threads) + ".";
  auto read = [&](const std::string &key, double &value, bool allowZero) {
    const double v = model->get(key, -1);
    if (!std::isfinite(v) || v < 0 || (!allowZero && v == 0))
      return false;
    value = v;
    ++r.measured;
    return true;
  };
  read(cpu + "producer_gbps", r.produce, false);
  read(cpu + "dispatch_us", r.dispatch, true);
  read(kind + "submit_us", r.submit, true);
  if (!read(kind + "h2d_gbps", r.transfer, false) && pinned)
    read("pcie.h2d_gbps", r.transfer, false);
  return r;
}

IndexedDecision estimate(const IndexedSchedule &p, const Rates &r) {
  IndexedDecision d;
  d.selected = p;
  d.evidence = r.measured == 4 ? "calibrated"
               : r.measured    ? "partial_calibration"
                               : "heuristic";
  const double bytes = double(p.chunks - 1) * p.chunkBytes + p.tailBytes;
  const bool ring = p.mode == "chunked";
  const double produce = 0.001 / r.produce;
  const double transfer = 0.001 / r.transfer;
  d.producerUs = bytes * produce + (ring ? p.chunks : 1) * r.dispatch;
  d.submitUs = p.chunks * r.submit;
  d.copyUs = bytes * transfer;
  if (p.chunks == 1 || (ring && p.buffers == 1) || p.pageableBytes) {
    // A one-slot ring waits before reuse. Do not credit overlap to pageable
    // or mixed staging where submission may block the producer.
    d.estimateUs = d.producerUs + d.submitUs + d.copyUs;
  } else {
    // One serialized copy engine. Fill, n-2 full periods, last full copy
    // overlapping tail production, then drain. The streamed producer has
    // one worker dispatch for the entire wire.
    const double start = ring ? 0 : r.dispatch;
    const double overhead = r.submit + (ring ? r.dispatch : 0);
    const double full = p.chunkBytes * produce + overhead;
    const double copy = p.chunkBytes * transfer;
    const double tail = p.tailBytes * produce + overhead;
    d.estimateUs = start + full + (p.chunks - 2) * std::max(full, copy) +
                   std::max(copy, tail) + p.tailBytes * transfer;
  }
  return d;
}
} // namespace

IndexedDecision selectIndexedSchedule(const std::vector<IndexedSchedule> &plans,
                                      TransferOptions &execution) {
  const auto &configured = plans.front();
  const auto *model = execution.indexedCalibration;
  const auto pinned = ratesFor(model, configured.threads, true);
  const auto pageable = ratesFor(model, configured.threads, false);
  const bool forced =
      !execution.pipelineTypedH2D || execution.chunkSizeOverride;
  IndexedDecision best;
  double lowest = std::numeric_limits<double>::infinity();
  for (const auto &p : plans) {
    if (forced && &p != &configured)
      break;
    if (!p.exclusion.empty())
      continue;
    auto d = estimate(p, p.pageableBytes ? pageable : pinned);
    // A finite input can still overflow when scaled to the current wire.
    // A bad prediction must never turn into a resource rejection.
    if (!std::isfinite(d.estimateUs))
      d = estimate(p, ratesFor(nullptr, p.threads, !p.pageableBytes));
    // Resolve ties in enumeration order, with the incumbent first.
    if (d.estimateUs < lowest) {
      lowest = d.estimateUs;
      best = std::move(d);
    }
  }
  if (best.selected.mode.empty()) {
    // Leave rejection, consumption and completion to the original dispatch.
    best.selected = configured;
    best.evidence = "unavailable";
    best.reason = "no_feasible_schedule";
  } else {
    best.reason =
        configured.exclusion.empty() ? "minimum_cost" : "incumbent_excluded";
  }
  if (forced) {
    best.reason =
        execution.pipelineTypedH2D ? "explicit_chunk" : "explicit_whole";
    return best;
  }
  const auto &choice = best.selected;
  if (!choice.exclusion.empty())
    return best;
  // A streamed plan is eligible only when the unmodified execution already
  // streams. Preserve the original pipeline label when it wins.
  if (choice.mode == "chunked") {
    execution.chunkSizeOverride = choice.targetBytes;
    execution.nBuffers = static_cast<int>(choice.buffers);
  } else if (choice.mode == "whole" && configured.mode != "whole") {
    execution.pipelineTypedH2D = false;
  }
  return best;
}
} // namespace reloc::dispatch
