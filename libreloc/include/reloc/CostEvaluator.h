//===- CostEvaluator.h - completed graph costs and selection ----*- C++ -*-===//
#ifndef RELOC_COSTEVALUATOR_H
#define RELOC_COSTEVALUATOR_H

#include "reloc/D2HCandidates.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace reloc::costmodel {

/// The caller fingerprints the graph (including backend options), completion
/// endpoint, hardware/software target and resource state. No discovery or
/// implicit reuse. The plan key includes all variable fields in wire v5.
struct CostContext {
  std::string plan, graph, endpoint, target, state;
  bool fusionKnown = false;

  /// Keep exact bound parameter values out of printable keys and reports.
  std::shared_ptr<const std::vector<uint8_t>> parameterBytes = nullptr;

  static CostContext forTyped(const TypedBoundPlan &, TransferDirection,
                              bool cuda, int threads, std::string target,
                              std::string state);

  static CostContext forD2H(const D2HPlan &, std::string graph,
                            std::string endpoint, std::string target,
                            std::string state, bool fusionKnown);
};

inline constexpr const char *kIntactFX = "intact_fx";

/// Lower confidence bound on incumbent minus row, from matched rounds.
struct PairedSaving {
  std::string baselineEvidenceId;
  double lowerUs = 0;
};

/// All times are in microseconds for one completed call. Component times
/// explain the inclusive median and are never added to it.
struct CompletedCost {
  CostContext context;
  std::string rowId, evidenceId;
  double lowerUs = 0, medianUs = 0, upperUs = 0;
  std::map<std::string, double> componentsUs = {};
  std::optional<PairedSaving> paired = std::nullopt;
};

struct UnknownCost {
  std::string reason;
};
using Estimate = std::variant<UnknownCost, CompletedCost>;

/// Exact lookup only. A price by itself grants no execution capability.
Estimate estimate(const CostContext &, const std::string &rowId,
                  const std::vector<CompletedCost> &evidence);

struct SavingsPolicy {
  double minSavingUs = 10;
  double relativeMargin = 0.05;
};

struct RowAssessment {
  std::string id;
  uint64_t deviceBytes, pinnedBytes;
  std::optional<std::string> exclusion;
  // Hard exclusions precede pricing. A pinning comparison may subsequently
  // exclude a priced row, in which case both observations are preserved.
  std::optional<Estimate> cost;
};

struct Comparison {
  std::string id;
  double savingLowerUs, requiredUs;
  bool paired;
};

enum class GraphAction { KeepFX, Choose };
struct ImplementationDecision {
  Estimate baseline;
  std::vector<RowAssessment> rows;
  std::string reason;
  std::optional<std::string> selectedId;
  std::optional<Comparison> comparison;
};

struct GraphDecision : ImplementationDecision {
  GraphAction action = GraphAction::KeepFX;
};

/// A blocking placement can compare rows with different wire dtypes and
/// reuse states. Capability and the executable incumbent come from the caller.
struct PlacementRow {
  std::string id, state;
  uint64_t wireBytes;
  std::optional<std::string> exclusion = std::nullopt;
  uint64_t deviceBytes = 0;
};

struct PlacementBinding {
  std::string plan;   // recipe family, concrete shape and strides
  std::string target; // hardware, execution options and load context

  CostContext context(const std::string &state, uint64_t wireBytes) const;
  ImplementationDecision select(const std::string &incumbent,
                                const std::vector<PlacementRow> &,
                                const std::vector<CompletedCost> &,
                                const SavingsPolicy & = {}) const;
};

/// Standalone typed dispatch has an executable CPU incumbent. The caller
/// declares the live target and execution state independently of evidence.
struct TypedCosts {
  std::string target, state;
  std::vector<CompletedCost> evidence;
  SavingsPolicy margins = {};
};

/// Use the capability of this exact program. Unknown or inconclusive
/// comparisons keep cpu_reference. Never grants a new graph rewrite.
ImplementationDecision selectTyped(const TypedBoundPlan &, TransferDirection,
                                   bool cuda, int threads,
                                   const dispatch::Capability &,
                                   const TypedCosts &);

/// Evaluate a static D2H graph before any mutation. The incumbent is the
/// intact graph. No invocation of an executor or legacy dispatch policy.
GraphDecision select(const D2HPlan &, const CostContext &,
                     const std::vector<CompletedCost> &evidence,
                     const D2HCapabilities &, const D2HPolicy &,
                     const SavingsPolicy & = {});

} // namespace reloc::costmodel
#endif
