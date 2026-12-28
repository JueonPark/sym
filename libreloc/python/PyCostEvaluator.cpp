//===- PyCostEvaluator.cpp - shared completed-cost bindings ---------------===//

#include "PyCostEvaluator.h"
#include "PyPinning.h"
#include "reloc/CostEvaluator.h"

#include <pybind11/stl.h>

namespace py = pybind11;
using namespace reloc::costmodel;
using namespace pybind11::literals;

namespace {
py::dict report(const Estimate &estimate) {
  if (auto *unknown = std::get_if<UnknownCost>(&estimate))
    return py::dict("status"_a = "unknown", "reason"_a = unknown->reason);
  const auto &cost = std::get<CompletedCost>(estimate);
  py::dict result("status"_a = "known", "evidence_id"_a = cost.evidenceId,
                  "lower_us"_a = cost.lowerUs, "median_us"_a = cost.medianUs,
                  "upper_us"_a = cost.upperUs,
                  "components_us"_a = cost.componentsUs);
  if (cost.paired)
    result["paired"] =
        py::make_tuple(cost.paired->baselineEvidenceId, cost.paired->lowerUs);
  return result;
}

py::dict decisionReport(const ImplementationDecision &decision) {
  py::list rows;
  for (const auto &row : decision.rows) {
    py::dict description("id"_a = row.id, "device_bytes"_a = row.deviceBytes,
                         "pinned_bytes"_a = row.pinnedBytes,
                         "exclusion"_a = row.exclusion,
                         "estimate"_a = py::none());
    if (row.cost)
      description["estimate"] = report(*row.cost);
    rows.append(std::move(description));
  }
  py::dict result("reason"_a = decision.reason,
                  "selected_id"_a = decision.selectedId,
                  "baseline"_a = report(decision.baseline), "rows"_a = rows,
                  "comparison"_a = py::none());
  if (const auto &c = decision.comparison)
    result["comparison"] = py::dict("id"_a = c->id, "paired"_a = c->paired,
                                    "saving_lower_us"_a = c->savingLowerUs,
                                    "required_us"_a = c->requiredUs);
  return result;
}
py::dict report(const GraphDecision &decision) {
  auto result = decisionReport(decision);
  result["action"] =
      decision.action == GraphAction::Choose ? "choose" : "keep_fx";
  return result;
}
} // namespace

py::dict typedDecisionReport(const ImplementationDecision &decision) {
  return decisionReport(decision);
}

void registerCostEvaluatorBindings(py::module_ &m) {
  py::class_<CostContext>(m, "CostContext")
      .def(py::init(&CostContext::forD2H), "plan"_a, py::kw_only(), "graph"_a,
           "endpoint"_a, "target"_a, "state"_a, "fusion_known"_a.noconvert())
      .def_readonly("plan_key", &CostContext::plan)
      .def_readonly("graph", &CostContext::graph)
      .def_readonly("endpoint", &CostContext::endpoint)
      .def_readonly("target", &CostContext::target)
      .def_readonly("state", &CostContext::state)
      .def_readonly("fusion_known", &CostContext::fusionKnown);

  py::class_<CompletedCost>(m, "CompletedCost")
      .def(py::init([](CostContext context, std::string row,
                       std::string evidence, double lower, double median,
                       double upper, std::map<std::string, double> components,
                       std::optional<std::pair<std::string, double>> paired) {
             CompletedCost cost{std::move(context),
                                std::move(row),
                                std::move(evidence),
                                lower,
                                median,
                                upper,
                                std::move(components)};
             if (paired)
               cost.paired =
                   PairedSaving{std::move(paired->first), paired->second};
             return cost;
           }),
           "context"_a, "row_id"_a, "evidence_id"_a, py::kw_only(),
           "lower_us"_a, "median_us"_a, "upper_us"_a,
           "components_us"_a = py::dict(), "paired"_a = py::none());

  py::class_<PlacementRow>(m, "PlacementRow")
      .def(py::init<std::string, std::string, uint64_t,
                    std::optional<std::string>, uint64_t>(),
           "id"_a, "state"_a, "wire_bytes"_a, "exclusion"_a = py::none(),
           "device_bytes"_a = 0);
  py::class_<PlacementBinding>(m, "PlacementBinding")
      .def(py::init<std::string, std::string>(), "plan"_a, "target"_a)
      .def("context", &PlacementBinding::context, "state"_a, "wire_bytes"_a)
      .def(
          "select",
          [](const PlacementBinding &binding, const std::string &incumbent,
             const std::vector<PlacementRow> &rows,
             const std::vector<CompletedCost> &evidence, double floor,
             double relative) {
            return decisionReport(
                binding.select(incumbent, rows, evidence, {floor, relative}));
          },
          "incumbent"_a, "rows"_a, "evidence"_a, py::kw_only(),
          "min_saving_us"_a = SavingsPolicy{}.minSavingUs,
          "relative_margin"_a = SavingsPolicy{}.relativeMargin);

  py::class_<TypedCosts>(m, "TypedCosts")
      .def(py::init([](std::string target, std::string state,
                       std::vector<CompletedCost> evidence, double floor,
                       double relative) {
             return TypedCosts{std::move(target),
                               std::move(state),
                               std::move(evidence),
                               {floor, relative}};
           }),
           py::kw_only(), "target"_a, "state"_a, "evidence"_a,
           "min_saving_us"_a = SavingsPolicy{}.minSavingUs,
           "relative_margin"_a = SavingsPolicy{}.relativeMargin)
      .def_readonly("target", &TypedCosts::target)
      .def_readonly("state", &TypedCosts::state);

  m.def(
      "estimate",
      [](const CostContext &context, const std::string &row,
         const std::vector<CompletedCost> &evidence) {
        return report(estimate(context, row, evidence));
      },
      "context"_a, "row_id"_a, "evidence"_a,
      "Look up the exact completed-call measurement or return an explicit "
      "unknown.");

  m.def(
      "select",
      [](const reloc::D2HPlan &plan, const CostContext &context,
         const std::vector<CompletedCost> &evidence, bool triton, bool pinned,
         uint64_t deviceLimit, uint64_t pinnedLimit, const std::string &pinning,
         uint64_t threshold, std::optional<uint32_t> cut, bool allowTriton,
         double floor, double relative) {
        D2HPolicy policy{deviceLimit, pinnedLimit, parsePinning(pinning),
                         threshold,   cut,         allowTriton};
        return report(select(plan, context, evidence, {triton, pinned}, policy,
                             {floor, relative}));
      },
      "plan"_a, "context"_a, "evidence"_a, py::kw_only(),
      "triton"_a.noconvert(), "pinned_available"_a.noconvert() = true,
      "max_device_bytes"_a = D2HPolicy{}.maxDeviceBytes,
      "max_pinned_bytes"_a = 0, "pinning"_a = "auto", "min_pinned_bytes"_a = 0,
      "force_cut"_a = py::none(), "allow_triton"_a.noconvert() = true,
      "min_saving_us"_a = SavingsPolicy{}.minSavingUs,
      "relative_margin"_a = SavingsPolicy{}.relativeMargin,
      "Compare eligible D2H rows with intact FX without changing dispatch.");
}
