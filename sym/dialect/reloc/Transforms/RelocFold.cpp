//===- RelocFold.cpp - Fold reloc chains into single plans ----------------===//
//
// The P1b fold pass (#B4): walks maximal straight-line reloc.* chains,
// folds them through the transfer functions, and materializes each result
// as a reloc.plan_result op. Bail semantics are all-or-nothing per chain
// (issue #15 design decision 2): any bail marks the whole chain with the
// reloc.fallback unit attribute and leaves the IR intact.
//
//===----------------------------------------------------------------------===//

#include "PlanBuilder.h"
#include "RelocDialect.h"
#include "RelocPasses.h"
#include "RelocUtils.h"
#include "SymDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
namespace reloc {

#define GEN_PASS_DEF_RELOCFOLDPASS
#include "RelocPasses.h.inc"

namespace {

/// Discardable marker for chains left to per-op fallback. Also serves as a
/// manual opt-out: marked ops are never folded.
constexpr StringLiteral kFallbackAttrName = "reloc.fallback";

/// C2: stable reason recorded next to the marker on chains that contain a
/// typed value transform ("structural", "marked", "layout_bail",
/// "fill_not_foldable", "pad_stage", ...). Layout-only chains keep their v0
/// marking (the unit attribute alone), so existing output is unchanged.
constexpr StringLiteral kFallbackReasonAttrName = "reloc.fallback_reason";

struct RelocFoldPass : public impl::RelocFoldPassBase<RelocFoldPass> {
  using RelocFoldPassBase::RelocFoldPassBase;

  void runOnOperation() override {
    // Collect tails first: rewriting invalidates walk iteration.
    SmallVector<Operation *> tails;
    getOperation().walk([&](Operation *op) {
      if (!isFoldableChainOp(op))
        return;
      for (Operation *user : op->getResult(0).getUsers())
        if (isFoldableChainOp(user))
          return;
      tails.push_back(op);
    });
    for (Operation *tail : tails)
      if (failed(processChain(tail)))
        return signalPassFailure();
  }

  /// Mark every chain op for per-op fallback; the chain stays intact. A
  /// chain with a typed op or window also records `reason` (only where none is
  /// recorded yet, so re-marking never rewrites the first run's reason).
  LogicalResult markFallback(ArrayRef<Operation *> chain, StringRef reason) {
    bool typed = llvm::any_of(chain, [](Operation *op) {
      return isTypedValueTransformOp(op) || isa<WindowOp>(op);
    });
    for (Operation *op : chain) {
      op->setAttr(kFallbackAttrName, UnitAttr::get(&getContext()));
      if ((typed || reason == "binding_contract") &&
          !op->hasAttr(kFallbackReasonAttrName))
        op->setAttr(kFallbackReasonAttrName,
                    StringAttr::get(&getContext(), reason));
    }
    return success();
  }

  LogicalResult processChain(Operation *tail) {
    // Walk back the straight line to the chain root.
    SmallVector<Operation *> chain;
    Operation *def = tail;
    while (def && isFoldableChainOp(def)) {
      chain.push_back(def);
      def = def->getOperand(0).getDefiningOp();
    }
    std::reverse(chain.begin(), chain.end());

    // The current plan builder assumes canonical storage. Never lose an
    // explicit contract by folding a strided operand as a dense tensor.
    for (Operation *parent = tail->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto contract = parent->getAttrOfType<ContractAttr>("reloc.contract");
      if (contract && !contract.hasImplicitLayoutsAndNoGuards())
        return markFallback(chain, "binding_contract");
    }

    // Already marked (previous bail or manual opt-out): re-mark the whole
    // chain rather than leaving it alone. A prior pass (or a hand-authored
    // marker on any single member) must not leave the chain's other members
    // in a third state that is neither folded nor marked; re-marking closes
    // that gap. markFallback sets the same uniqued UnitAttr on every member,
    // so this is idempotent — a second run over already-marked output is
    // byte-identical.
    for (Operation *op : chain)
      if (op->hasAttr(kFallbackAttrName))
        return markFallback(chain, "marked");

    // Structural bail (a): a non-tail member's value escapes the chain;
    // folding it away would need partial folding (and erasing it would be
    // invalid). All-or-nothing: mark and keep.
    for (Operation *op : chain)
      if (op != tail && !op->getResult(0).hasOneUse())
        return markFallback(chain, "structural");

    // Structural bail (b) — sandwich interruption: a non-reloc op sits
    // between two foldable segments (reloc -> X -> reloc). Both segments
    // fall back rather than folding partially; each side detects X from its
    // own end. The upstream and downstream checks below are depth-1 mirrors
    // of each other (X's operand-defs vs. X's result-users): whichever side
    // of the sandwich a chain sits on, it self-detects X, so marking is
    // order-independent between the two segments.
    if (Operation *rootDef = chain.front()->getOperand(0).getDefiningOp())
      if (!isFoldableChainOp(rootDef) &&
          !isa<PlanResultOp, TypedPlanResultOp, IndexedPlanResultOp,
               WindowPlanResultOp>(rootDef))
        for (Value operand : rootDef->getOperands())
          if (operand.getDefiningOp() &&
              isFoldableChainOp(operand.getDefiningOp()))
            return markFallback(chain, "structural");
    for (Operation *user : tail->getResult(0).getUsers())
      if (!isFoldableChainOp(user) &&
          !isa<PlanResultOp, TypedPlanResultOp, IndexedPlanResultOp,
               WindowPlanResultOp>(user))
        for (Value result : user->getResults())
          for (Operation *downstream : result.getUsers())
            if (isFoldableChainOp(downstream))
              return markFallback(chain, "structural");

    if (llvm::any_of(chain,
                     [](Operation *op) { return isa<IndexSelectOp>(op); })) {
      auto select = dyn_cast<IndexSelectOp>(chain.front());
      if (!select || chain.size() > 2 ||
          (chain.size() == 2 && !isa<CastOp>(tail)))
        return markFallback(chain, "indexed_chain_unsupported");
      auto descriptor = [&](Type type) {
        auto tensor = cast<sym::SymbolicTensorType>(type);
        return TensorDescAttr::get(&getContext(), tensor.getShape(), {},
                                   sym::ConstantExprAttr::get(&getContext(), 0),
                                   tensor.getElementType());
      };
      StringRef policy =
          chain.size() == 1
              ? "exact"
              : stringifyNumericPolicy(cast<CastOp>(tail).getPolicy());
      auto plan = IndexedPlanAttr::getChecked(
          [&] { return tail->emitError(); }, &getContext(),
          descriptor(select.getInput().getType()),
          descriptor(select.getIndices().getType()),
          descriptor(tail->getResult(0).getType()), policy);
      if (!plan)
        return failure();
      OpBuilder rewriter(tail);
      auto result = rewriter.create<IndexedPlanResultOp>(
          tail->getLoc(), tail->getResult(0).getType(), select.getInput(),
          select.getIndices(), plan);
      tail->getResult(0).replaceAllUsesWith(result.getResult());
      for (Operation *op : llvm::reverse(chain))
        op->erase();
      return success();
    }

    // Fold front-to-back; any transfer-function bail falls the whole
    // chain back (all-or-nothing). A typed transfer function leaves its
    // stable reason in the builder; layout bails report "layout_bail".
    Value root = chain.front()->getOperand(0);
    if (llvm::any_of(chain, [](Operation *op) { return isa<WindowOp>(op); })) {
      // Prove all extents and byte counts before constructing any strides.
      auto bounded = [](Value v) {
        return staticElementCount(cast<sym::SymbolicTensorType>(v.getType()))
            .has_value();
      };
      if (!bounded(root) || llvm::any_of(chain, [&](Operation *op) {
            if (!bounded(op->getResult(0)))
              return true;
            if (auto pad = dyn_cast<PadOp>(op))
              return !isa<sym::ConstantExprAttr>(pad.getLo()) ||
                     !isa<sym::ConstantExprAttr>(pad.getHi());
            return false;
          }))
        return markFallback(chain, "window_bounds");
    }
    PlanBuilder builder(cast<sym::SymbolicTensorType>(root.getType()));
    for (Operation *op : chain)
      if (failed(foldChainOp(builder, op)))
        return markFallback(chain, builder.bailReason.empty()
                                       ? StringRef("layout_bail")
                                       : StringRef(builder.bailReason));

    if (builder.sourceBase && !builder.pads.empty()) {
      // Pad order is not encoded at corners shared by two axes. Only
      // identical fused values make such writes independent of that order.
      if (llvm::any_of(builder.pads, [&](const PlanPad &pad) {
            return pad.value != builder.pads.front().value;
          }))
        return markFallback(chain, "window_fill_order");
    }

    OpBuilder rewriter(tail);
    Value materialized;
    auto windowResult = [&](Attribute attr) -> Value {
      return rewriter.create<WindowPlanResultOp>(
          tail->getLoc(), tail->getResult(0).getType(), root,
          rewriter.getI64IntegerAttr(*builder.sourceBase), attr);
    };
    if (!builder.stages.empty()) {
      // C2: at least one value stage folded -> a typed plan. In-pass
      // verification through TypedPlanAttr::getChecked; a null plan is a
      // pass error, never a silent skip.
      TypedPlanAttr typed = builder.finalizeTyped(tail->getLoc());
      if (!typed)
        return failure(); // getChecked already emitted the diagnostic
      if (canonicalize) {
        typed = canonicalizeTypedPlan(typed, tail->getLoc());
        if (!typed)
          return failure();
      }
      if (builder.sourceBase)
        materialized = windowResult(typed);
      else
        materialized = rewriter.create<TypedPlanResultOp>(
            tail->getLoc(), tail->getResult(0).getType(), root, typed);
    } else {
      // In-pass verification: finalize builds the plan through
      // PlanAttr::getChecked. A null plan means the P1a verifier rejected
      // our own fold output - a pass error, never a silent skip. (The
      // transfer functions only construct verifier-clean plans, so this is
      // defensive.)
      PlanAttr plan = builder.finalize(tail->getLoc());
      if (!plan)
        return failure(); // getChecked already emitted the diagnostic

      // #B5: canonicalize so equivalent chains materialize identical plans
      // (skipped under canonicalize=false, the attribution mode).
      if (canonicalize) {
        plan = canonicalizePlan(plan, tail->getLoc(), !builder.sourceBase);
        if (!plan)
          return failure(); // getChecked already emitted the diagnostic
      }

      if (builder.sourceBase)
        materialized = windowResult(plan);
      else
        materialized = rewriter.create<PlanResultOp>(
            tail->getLoc(), tail->getResult(0).getType(), root, plan);
    }
    tail->getResult(0).replaceAllUsesWith(materialized);
    // Erase tail-first: each predecessor's single use dies with its
    // successor.
    for (auto it = chain.rbegin(); it != chain.rend(); ++it)
      (*it)->erase();
    return success();
  }
};

} // namespace
} // namespace reloc
} // namespace mlir
