//===- CostEvaluator.cpp - exact completed costs and graph decisions ------===//

#include "reloc/CostEvaluator.h"
#include "reloc/Version.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace reloc::costmodel {
namespace {

std::string planKey(const D2HPlan &plan) {
  std::string key = "d2h.v" + std::to_string(kD2HWireFormatVersion) + "/" +
                    std::to_string(plan.scale) + "/" +
                    std::to_string(plan.originalCut);
  for (auto extent : plan.shape)
    key += "/" + std::to_string(extent);
  return key;
}

bool matches(const CostContext &a, const CostContext &b) {
  return a.plan == b.plan && a.graph == b.graph && a.endpoint == b.endpoint &&
         a.target == b.target && a.state == b.state &&
         a.fusionKnown == b.fusionKnown;
}

bool known(const std::string &id) { return !id.empty() && id != "unknown"; }

bool nonnegative(double value) { return std::isfinite(value) && value >= 0; }

bool valid(const CompletedCost &cost) {
  if (!known(cost.evidenceId) || !nonnegative(cost.lowerUs) ||
      !std::isfinite(cost.medianUs) || cost.medianUs <= 0 ||
      !std::isfinite(cost.upperUs) || cost.lowerUs > cost.medianUs ||
      cost.medianUs > cost.upperUs)
    return false;
  for (const auto &[name, us] : cost.componentsUs)
    if (name.empty() || !nonnegative(us))
      return false;
  return !cost.paired || (known(cost.paired->baselineEvidenceId) &&
                          std::isfinite(cost.paired->lowerUs));
}

double required(const CompletedCost &baseline, const SavingsPolicy &policy) {
  return std::max(policy.minSavingUs, policy.relativeMargin * baseline.lowerUs);
}

const CompletedCost *priced(const RowAssessment &row) {
  if (row.exclusion || !row.cost)
    return nullptr;
  return std::get_if<CompletedCost>(&*row.cost);
}

// Under automatic pinning, compare the same provider and stage partition.
// A faster unrelated pageable implementation cannot establish this gain.
void checkPinning(const std::vector<D2HCandidate> &candidates,
                  std::vector<RowAssessment> &rows,
                  const SavingsPolicy &policy) {
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &candidate = candidates[i];
    auto *cost = priced(rows[i]);
    if (!candidate.pinned || !cost)
      continue;
    auto match = std::find_if(
        candidates.begin(), candidates.end(), [&](const auto &other) {
          return !other.pinned && other.cut == candidate.cut &&
                 other.fused == candidate.fused;
        });
    auto *pageable = match == candidates.end()
                         ? nullptr
                         : priced(rows[match - candidates.begin()]);
    if (!pageable)
      rows[i].exclusion = "pageable_cost_unknown";
    else if (pageable->lowerUs - cost->upperUs <= required(*pageable, policy))
      rows[i].exclusion = "insufficient_pinning_gain";
  }
}

void compare(GraphDecision &decision, const SavingsPolicy &policy) {
  const auto *baseline = std::get_if<CompletedCost>(&decision.baseline);
  if (!baseline) {
    decision.reason = "baseline_cost_unknown";
    return;
  }
  const RowAssessment *best = nullptr;
  auto rank = [](const RowAssessment &r) {
    return std::tie(priced(r)->upperUs, r.deviceBytes, r.pinnedBytes, r.id);
  };
  for (const auto &row : decision.rows)
    if (priced(row) && (!best || rank(row) < rank(*best)))
      best = &row;
  if (!best) {
    bool eligible = std::any_of(decision.rows.begin(), decision.rows.end(),
                                [](const auto &row) { return !row.exclusion; });
    decision.reason =
        eligible ? "no_priced_candidate" : "no_eligible_candidate";
    return;
  }

  const auto &cost = *priced(*best);
  bool paired =
      cost.paired && cost.paired->baselineEvidenceId == baseline->evidenceId;
  double saving =
      paired ? cost.paired->lowerUs : baseline->lowerUs - cost.upperUs;
  decision.comparison =
      Comparison{best->id, saving, required(*baseline, policy), paired};
  if (saving <= decision.comparison->requiredUs) {
    decision.reason = "insufficient_gain";
    return;
  }
  decision.action = GraphAction::Choose;
  decision.reason = "profitable";
  decision.selectedId = best->id;
}

} // namespace

CostContext CostContext::forD2H(const D2HPlan &plan, std::string graph,
                                std::string endpoint, std::string target,
                                std::string state, bool fusionKnown) {
  return {planKey(plan),     std::move(graph), std::move(endpoint),
          std::move(target), std::move(state), fusionKnown};
}

Estimate estimate(const CostContext &context, const std::string &rowId,
                  const std::vector<CompletedCost> &evidence) {
  if (!context.fusionKnown)
    return UnknownCost{"unknown_fusion_context"};
  if (!known(context.plan) || !known(context.graph) ||
      !known(context.endpoint) || !known(context.target) ||
      !known(context.state) || !known(rowId))
    return UnknownCost{"incomplete_context"};

  const CompletedCost *match = nullptr;
  for (const auto &record : evidence) {
    if (record.rowId != rowId || !matches(context, record.context))
      continue;
    if (match)
      return UnknownCost{"ambiguous_evidence"};
    match = &record;
  }
  if (!match)
    return UnknownCost{"no_matching_evidence"};
  if (!valid(*match))
    return UnknownCost{"invalid_evidence"};
  return *match;
}

GraphDecision select(const D2HPlan &plan, const CostContext &context,
                     const std::vector<CompletedCost> &evidence,
                     const D2HCapabilities &target, const D2HPolicy &limits,
                     const SavingsPolicy &policy) {
  if (!nonnegative(policy.minSavingUs) || !nonnegative(policy.relativeMargin))
    throw std::invalid_argument(
        "savings margins must be finite and nonnegative");
  if (limits.forceCut && *limits.forceCut >= plan.cuts.size())
    throw std::invalid_argument("force_cut must be a boundary from 0 to 5");

  const bool mismatch = context.plan != planKey(plan);
  auto lookup = [&](const std::string &id) -> Estimate {
    if (mismatch)
      return UnknownCost{"plan_mismatch"};
    return estimate(context, id, evidence);
  };
  auto candidates = describeD2H(plan, target, limits);
  GraphDecision decision;
  decision.baseline = lookup(kIntactFX);
  decision.rows.reserve(candidates.size());
  for (const auto &row : candidates) {
    if (auto *exclusion = std::get_if<dispatch::Exclusion>(&row.availability)) {
      decision.rows.push_back({exclusion->id, row.deviceBytes, row.pinnedBytes,
                               exclusion->reason, std::nullopt});
    } else {
      const auto &id = std::get<dispatch::Implementation>(row.availability).id;
      decision.rows.push_back(
          {id, row.deviceBytes, row.pinnedBytes, std::nullopt, lookup(id)});
    }
  }
  if (mismatch)
    decision.reason = "plan_mismatch";
  else if (!context.fusionKnown)
    decision.reason = "unknown_fusion_context";
  else {
    if (limits.pinning == PinningPolicy::Auto)
      checkPinning(candidates, decision.rows, policy);
    compare(decision, policy);
  }
  return decision;
}
} // namespace reloc::costmodel
