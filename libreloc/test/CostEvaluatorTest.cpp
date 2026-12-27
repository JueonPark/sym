#include "reloc/CostEvaluator.h"
#include "gtest/gtest.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace {
using namespace reloc;
using namespace reloc::costmodel;

D2HPlan plan() {
  const uint8_t data[56] = {'R', 'P', 'L', 'N', 5, 0, 0, 0, 0, 0, 0, 0, 127,
                            0,   0,   0,   0,   0, 0, 0, 1, 0, 0, 0, 0, 0,
                            0,   0,   1,   0,   0, 0, 2, 0, 0, 0, 3, 0, 0,
                            0,   4,   0,   0,   0, 5, 0, 0, 0, 34};
  return std::get<D2HPlan>(decodeD2HPlan(data, sizeof(data)));
}

TEST(CostEvaluator, SharedDecisions) {
  auto program = plan();
  auto measured = CostContext::forD2H(program, "graph", "completed_graph", "A",
                                      "cold", true);
  std::ifstream input(std::filesystem::path(__FILE__).parent_path() /
                      "cost-decisions.txt");
  ASSERT_TRUE(input);
  std::string line;
  unsigned count = 0;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    SCOPED_TRACE(line);
    auto context = measured;
    D2HCapabilities target;
    D2HPolicy limits;
    SavingsPolicy margins;
    std::string name, pair, expected, reason;
    double baseline, cut0, cut1, cut2, fused;
    std::istringstream fields(line);
    ASSERT_TRUE(fields >> name >> context.target >> context.fusionKnown >>
                target.triton >> limits.maxDeviceBytes >> margins.minSavingUs >>
                margins.relativeMargin >> baseline >> cut0 >> cut1 >> cut2 >>
                fused >> pair >> expected >> reason);
    std::vector<CompletedCost> evidence;
    if (baseline)
      evidence.push_back({measured, "intact_fx", "sample-intact_fx", baseline,
                          baseline + 10, baseline + 20});
    auto add = [&](std::string id, double upper) {
      if (upper)
        evidence.push_back(
            {measured, id, "sample-" + id, upper - 20, upper - 10, upper});
    };
    add("torch_stages.v1@0/pageable", cut0);
    if (pair != "-") {
      ASSERT_GT(cut0, 0);
      evidence.back().paired =
          PairedSaving{"sample-intact_fx", std::stod(pair)};
    }
    add("torch_stages.v1@2/pageable", cut2);
    add("torch_stages.v1@1/pageable", cut1);
    add("triton_pack.v1@5/pageable", fused);
    auto decision = select(program, context, evidence, target, limits, margins);
    EXPECT_EQ(decision.action,
              expected == "-" ? GraphAction::KeepFX : GraphAction::Choose);
    EXPECT_EQ(decision.selectedId.value_or("-"), expected);
    EXPECT_EQ(decision.reason, reason);
    EXPECT_EQ(decision.rows.size(), 14u);
    if (pair != "-") {
      ASSERT_TRUE(decision.comparison);
      EXPECT_TRUE(decision.comparison->paired);
      EXPECT_EQ(decision.comparison->savingLowerUs, std::stod(pair));
    }
    ++count;
  }
  EXPECT_GT(count, 0u);
}

TEST(CostEvaluator, CompletedTimeOwnsItsComponents) {
  auto program = plan();
  auto context = CostContext::forD2H(program, "graph", "completed_graph", "A",
                                     "cold", true);
  CompletedCost cost{
      context, "intact_fx", "trial", 90, 100, 120, {{"gpu", 50}, {"d2h", 35}}};
  auto result = estimate(context, cost.rowId, {cost});
  const auto &known = std::get<CompletedCost>(result);
  EXPECT_EQ(known.medianUs, 100);
  EXPECT_EQ(known.componentsUs.at("gpu"), 50);
  EXPECT_EQ(known.evidenceId, "trial");
  context.state = "warm";
  EXPECT_EQ(std::get<UnknownCost>(estimate(context, cost.rowId, {cost})).reason,
            "no_matching_evidence");
}
} // namespace
