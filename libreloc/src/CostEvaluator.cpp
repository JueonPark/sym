//===- CostEvaluator.cpp - exact completed costs and graph decisions ------===//

#include "reloc/CostEvaluator.h"
#include "reloc/Version.h"

#include <algorithm>
#include <cmath>
#include <set>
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
         a.fusionKnown == b.fusionKnown &&
         (a.parameterBytes == b.parameterBytes ||
          (a.parameterBytes && b.parameterBytes &&
           *a.parameterBytes == *b.parameterBytes));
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

void validate(const SavingsPolicy &policy) {
  if (!nonnegative(policy.minSavingUs) || !nonnegative(policy.relativeMargin))
    throw std::invalid_argument(
        "savings margins must be finite and nonnegative");
}

void compare(ImplementationDecision &decision, const SavingsPolicy &policy,
             const std::string &incumbent) {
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
    if (row.id != incumbent && priced(row) &&
        (!best || rank(row) < rank(*best)))
      best = &row;
  if (!best) {
    bool eligible = std::any_of(
        decision.rows.begin(), decision.rows.end(),
        [&](const auto &row) { return row.id != incumbent && !row.exclusion; });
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
  decision.reason = "profitable";
  decision.selectedId = best->id;
}

} // namespace

CostContext PlacementBinding::context(const std::string &state,
                                      uint64_t wireBytes) const {
  return {plan,
          "placement.v1/" + std::to_string(wireBytes),
          "completed_placement",
          target,
          state,
          true};
}

ImplementationDecision
PlacementBinding::select(const std::string &incumbent,
                         const std::vector<PlacementRow> &rows,
                         const std::vector<CompletedCost> &evidence,
                         const SavingsPolicy &policy) const {
  validate(policy);
  ImplementationDecision result;
  std::set<std::string> ids;
  bool found = false;
  for (const auto &row : rows) {
    if (!known(row.id) || !ids.insert(row.id).second || !row.wireBytes)
      throw std::invalid_argument("invalid or duplicate placement row");
    RowAssessment assessment{row.id, row.deviceBytes, 0, row.exclusion,
                             std::nullopt};
    if (!row.exclusion) {
      assessment.cost =
          estimate(context(row.state, row.wireBytes), row.id, evidence);
      if (row.id == incumbent) {
        result.baseline = *assessment.cost;
        found = true;
      }
    }
    result.rows.push_back(std::move(assessment));
  }
  if (!found)
    throw std::invalid_argument("placement requires an eligible incumbent");
  compare(result, policy, incumbent);
  if (!result.selectedId)
    result.selectedId = incumbent;
  return result;
}

// Serialize the semantic binding, never addresses, live views or timing advice.
// Length prefixes distinguish dimensions, postfix streams and parameter names.
CostContext CostContext::forTyped(const TypedBoundPlan &plan,
                                  TransferDirection direction, bool cuda,
                                  int threads, std::string target,
                                  std::string state) {
  if (threads < 1)
    throw std::invalid_argument("threads must be positive");
  std::string key = "typed.v" + std::to_string(kTypedWireFormatVersion);
  auto add = [&](auto x) {
    key += "/" + std::to_string(static_cast<uint64_t>(x));
  };
  auto array = [&](const auto &xs) {
    add(xs.size());
    for (auto x : xs)
      add(x);
  };
  auto type = [&](ElementType t) {
    add(t.kind);
    add(t.bitwidth);
  };
  auto parameters = std::make_shared<std::vector<uint8_t>>();
  auto parameter = [&](const BoundParameter &p) {
    add(p.present);
    if (!p.present)
      return;
    type(p.elementType);
    add(p.length);
    add(p.bindingName.size());
    key += ":" + p.bindingName;
    add(p.bytes.size());
    parameters->insert(parameters->end(), p.bytes.begin(), p.bytes.end());
  };

  add(direction);
  add(cuda);
  add(threads);
  array(plan.symbols);
  array(plan.sourceExtents);
  array(plan.resultExtents);
  type(plan.sourceType);
  type(plan.resultType);
  const auto &layout = plan.layout;
  array(layout.extents);
  array(layout.srcStrides);
  array(layout.dstStrides);
  array(layout.perm);
  add(layout.strategy);
  add(layout.requiredAlignments.size());
  for (const auto &alignment : layout.requiredAlignments) {
    add(alignment.axis);
    add(alignment.bytes);
  }
  add(layout.padRegions.size());
  for (const auto &pad : layout.padRegions) {
    add(pad.axis);
    add(pad.lo);
    add(pad.hi);
    add(pad.fillBits);
  }
  add(plan.fills.size());
  for (const auto &fill : plan.fills) {
    add(fill.dstAxis);
    add(fill.stage);
    type(fill.type);
    add(fill.bits);
  }
  add(plan.stages.size());
  for (const auto &stage : plan.stages) {
    add(stage.transform);
    add(stage.policy);
    type(stage.input.type);
    add(stage.input.signedness);
    type(stage.output.type);
    add(stage.output.signedness);
    array(stage.shape);
    add(stage.axis);
    add(stage.hasChannel);
    add(stage.channel.size());
    for (const auto &token : stage.channel) {
      add(token.op);
      add(token.value);
    }
    parameter(stage.scale);
    parameter(stage.zeroPoint);
  }
  return {std::move(key),   "typed.v1", "completed_dispatch", std::move(target),
          std::move(state), true,       std::move(parameters)};
}

ImplementationDecision selectTyped(const TypedBoundPlan &plan,
                                   TransferDirection direction, bool cuda,
                                   int threads,
                                   const dispatch::Capability &capability,
                                   const TypedCosts &costs) {
  validate(costs.margins);
  auto context = CostContext::forTyped(plan, direction, cuda, threads,
                                       costs.target, costs.state);
  auto incumbent = dispatch::typedId(direction, dispatch::kCpuReference);
  ImplementationDecision result;
  result.baseline = estimate(context, incumbent, costs.evidence);
  for (const auto &row : capability.eligible) {
    auto id = dispatch::typedId(direction, row.label());
    result.rows.push_back({id, static_cast<uint64_t>(row.deviceTempBytes), 0,
                           std::nullopt,
                           estimate(context, id, costs.evidence)});
  }
  for (const auto &row : capability.excluded)
    result.rows.push_back(
        {dispatch::typedId(direction, row.id), 0, 0, row.reason, std::nullopt});
  compare(result, costs.margins, incumbent);
  if (!result.selectedId)
    result.selectedId = incumbent;
  return result;
}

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
  validate(policy);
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
    compare(decision, policy, kIntactFX);
    if (decision.selectedId)
      decision.action = GraphAction::Choose;
  }
  return decision;
}
} // namespace reloc::costmodel
