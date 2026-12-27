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
    SmallVector<Operation *> backings;
    getOperation().walk([&](Operation *op) {
      if (isa<BroadcastOp, RepeatOp, RepeatInterleaveOp, UnbindOp>(op))
        backings.push_back(op);
    });
    for (Operation *op : backings)
      if (failed(processBacking(op)))
        return signalPassFailure();

    // Expand only the requested pieces. The verifier proves the prefix
    // sums fit the input axis. Window folding derives each physical map.
    SmallVector<SplitOp> splits;
    getOperation().walk([&](SplitOp op) { splits.push_back(op); });
    for (SplitOp op : splits)
      if (failed(processSplit(op)))
        return signalPassFailure();

    SmallVector<Operation *> placements;
    getOperation().walk([&](Operation *op) {
      if (isa<ConcatOp, CopyRegionsOp>(op))
        placements.push_back(op);
    });
    for (Operation *op : placements)
      if (failed(processPlacement(op)))
        return signalPassFailure();

    // A stack owns its pad chains. Prove the whole placement before
    // ordinary single-result folding can consume any of its operands.
    SmallVector<StackOp> stacks;
    getOperation().walk([&](StackOp op) { stacks.push_back(op); });
    for (StackOp op : stacks)
      if (failed(processStack(op)))
        return signalPassFailure();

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
      return isTypedValueTransformOp(op) ||
             isa<AsyncH2DOp, D2HOp, ClampUnitOp, ScaleOp, RoundEvenOp,
                 ToUInt8Op, WindowOp, MaskedFillOp, BroadcastOp, RepeatOp,
                 RepeatInterleaveOp, UnbindOp, SplitOp, StackOp, ConcatOp,
                 CopyRegionsOp>(op);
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

  LogicalResult processBacking(Operation *op) {
    auto input = op->getOperand(0);
    if (op->hasAttr(kFallbackAttrName) || !isa<BlockArgument>(input))
      return markFallback({op}, isa<RepeatInterleaveOp>(op) ? "interleave_input"
                                : isa<RepeatOp>(op)         ? "repeat_input"
                                : isa<BroadcastOp>(op)      ? "broadcast_input"
                                                            : "unbind_input");
    for (auto *parent = op->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto contract = parent->getAttrOfType<ContractAttr>("reloc.contract");
      if (contract && !contract.hasImplicitLayoutsAndNoGuards())
        return markFallback({op}, "binding_contract");
    }
    auto type = cast<sym::SymbolicTensorType>(input.getType());
    PlanAttr plan = PlanBuilder(type).finalize(op->getLoc());
    if (!plan)
      return failure();
    OpBuilder builder(op);
    auto backing =
        PlanResultOp::create(builder, op->getLoc(), type, input, plan);
    if (auto unbind = dyn_cast<UnbindOp>(op)) {
      SmallVector<int64_t> strides, offsets;
      if (failed(unbind.computeViews(strides, offsets)))
        return failure();
      auto views = UnbindViewsOp::create(
          builder, op->getLoc(), op->getResultTypes(), backing.getResult(),
          unbind.getOrderAttr(), unbind.getAxisAttr(),
          builder.getDenseI64ArrayAttr(strides),
          builder.getDenseI64ArrayAttr(offsets));
      op->replaceAllUsesWith(views.getResults());
    } else {
      SmallVector<int64_t> tiles, reads, writes;
      IntegerAttr count, axis;
      if (auto interleave = dyn_cast<RepeatInterleaveOp>(op)) {
        count = interleave.getCountAttr();
        axis = interleave.getAxisAttr();
        if (failed(interleave.computeTiles(tiles, reads, writes)))
          return failure();
      } else if (auto repeat = dyn_cast<RepeatOp>(op)) {
        if (failed(repeat.computeTiles(tiles, reads, writes)))
          return failure();
      } else if (failed(cast<BroadcastOp>(op).computeStrides(reads, writes))) {
        return failure();
      }
      DenseI64ArrayAttr tileAttr;
      if (!tiles.empty())
        tileAttr = builder.getDenseI64ArrayAttr(tiles);
      auto copy = BroadcastCopyOp::create(
          builder, op->getLoc(), op->getResult(0).getType(),
          backing.getResult(), count, axis, tileAttr,
          builder.getDenseI64ArrayAttr(reads),
          builder.getDenseI64ArrayAttr(writes));
      op->replaceAllUsesWith(copy->getResults());
    }
    op->erase();
    return success();
  }

  LogicalResult processSplit(SplitOp op) {
    if (op->hasAttr(kFallbackAttrName) || !isa<BlockArgument>(op.getInput()))
      return markFallback({op}, "split_input");
    for (auto *parent = op->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto contract = parent->getAttrOfType<ContractAttr>("reloc.contract");
      if (contract && !contract.hasImplicitLayoutsAndNoGuards())
        return markFallback({op}, "binding_contract");
    }
    SmallVector<int64_t> starts;
    int64_t offset = 0;
    for (int64_t size : op.getSizes()) {
      starts.push_back(offset);
      offset += size;
    }
    OpBuilder builder(op);
    for (auto [piece, result] :
         llvm::zip_equal(op.getPieces(), op.getOutputs())) {
      auto window = builder.create<WindowOp>(
          op.getLoc(), result.getType(), op.getInput(), op.getAxisAttr(),
          builder.getI64IntegerAttr(starts[piece]),
          builder.getI64IntegerAttr(op.getSizes()[piece]),
          builder.getI64IntegerAttr(1));
      result.replaceAllUsesWith(window.getResult());
    }
    op.erase();
    return success();
  }

  LogicalResult processPlacement(Operation *op) {
    // This path requires one independent dense input per interval. Leave
    // producers with more general address maps to their own folding rules.
    auto concat = dyn_cast<ConcatOp>(op);
    if (op->hasAttr(kFallbackAttrName) ||
        llvm::any_of(op->getOperands(),
                     [](Value v) { return !isa<BlockArgument>(v); }))
      return markFallback({op}, concat ? "concat_input" : "copy_input");
    for (auto *parent = op->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto contract = parent->getAttrOfType<ContractAttr>("reloc.contract");
      if (contract && !contract.hasImplicitLayoutsAndNoGuards())
        return markFallback({op}, "binding_contract");
    }
    SmallVector<int64_t> offsets;
    if (failed(concat ? concat.getRowOffsets(offsets)
                      : cast<CopyRegionsOp>(op).getByteOffsets(offsets)))
      return failure();
    OpBuilder builder(op);
    SmallVector<Value> segments;
    for (Value input : op->getOperands()) {
      PlanBuilder identity(cast<sym::SymbolicTensorType>(input.getType()));
      PlanAttr plan = identity.finalize(op->getLoc());
      if (!plan)
        return failure();
      segments.push_back(builder.create<WindowPlanResultOp>(
          op->getLoc(), input.getType(), input, builder.getI64IntegerAttr(0),
          plan));
    }
    auto bytes = builder.getDenseI64ArrayAttr(offsets);
    auto type = op->getResult(0).getType();
    Value result;
    if (concat)
      result = builder.create<ConcatPlanOp>(op->getLoc(), type, segments,
                                            concat.getAxisAttr(), bytes);
    else
      result = builder.create<CopyPlanOp>(
          op->getLoc(), type, segments,
          cast<CopyRegionsOp>(op).getOriginsAttr(), bytes);
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
    return success();
  }

  LogicalResult processStack(StackOp stack) {
    auto reject = [&] { return markFallback({stack}, "stack_chain"); };
    if (stack->hasAttr(kFallbackAttrName))
      return reject();
    for (auto *parent = stack->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto contract = parent->getAttrOfType<ContractAttr>("reloc.contract");
      if (contract && !contract.hasImplicitLayoutsAndNoGuards())
        return reject();
    }

    SmallVector<Operation *> pads;
    SmallVector<std::pair<Value, PlanAttr>> plans;
    for (Value input : stack.getInputs()) {
      size_t start = pads.size();
      Value root = input;
      while (auto pad = root.getDefiningOp<PadOp>()) {
        if (!root.hasOneUse() || pad->hasAttr(kFallbackAttrName) ||
            !isa<sym::ConstantExprAttr>(pad.getLo()) ||
            !isa<sym::ConstantExprAttr>(pad.getHi()))
          return reject();
        pads.push_back(pad);
        root = pad.getInput();
        if (!staticElementCount(cast<sym::SymbolicTensorType>(root.getType())))
          return reject();
      }
      if (!isa<BlockArgument>(root))
        return reject();
      PlanBuilder builder(cast<sym::SymbolicTensorType>(root.getType()));
      for (Operation *op : llvm::reverse(ArrayRef(pads).drop_front(start)))
        if (failed(foldChainOp(builder, op)))
          return reject();
      for (const PlanPad &pad : builder.pads)
        if (pad.value != builder.pads.front().value)
          return reject();
      PlanAttr plan = builder.finalize(stack.getLoc());
      if (!plan)
        return failure();
      plans.emplace_back(root, plan);
    }

    // StackOp verification bounds the entire dense byte footprint.
    auto batch = cast<sym::SymbolicTensorType>(stack.getResult().getType());
    int64_t bytes = *staticElementCount(batch) *
                    (batch.getElementType().getIntOrFloatBitWidth() / 8);
    int64_t slotBytes = bytes / stack.getNumOperands();
    OpBuilder rewriter(stack);
    SmallVector<Value> slots;
    SmallVector<int64_t> offsets;
    for (auto [i, plan] : llvm::enumerate(plans)) {
      slots.push_back(rewriter.create<WindowPlanResultOp>(
          stack.getLoc(), stack.getOperand(i).getType(), plan.first,
          rewriter.getI64IntegerAttr(0), plan.second));
      offsets.push_back(i * slotBytes);
    }
    auto result = rewriter.create<StackPlanOp>(
        stack.getLoc(), batch, slots, rewriter.getDenseI64ArrayAttr(offsets));
    stack.getResult().replaceAllUsesWith(result.getResult());
    stack.erase();
    for (Operation *pad : pads)
      pad->erase();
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
                     [](Operation *op) { return isa<AsyncH2DOp>(op); })) {
      // No synchronous host stage may observe pending producer writes.
      if (chain.size() != 1 || !isa<BlockArgument>(tail->getOperand(0)))
        return markFallback(chain, "async_h2d_chain");
      auto upload = cast<AsyncH2DOp>(tail);
      auto type = cast<sym::SymbolicTensorType>(upload.getInput().getType());
      int64_t bytes = *staticElementCount(type) *
                      (type.getElementType().getIntOrFloatBitWidth() / 8);
      OpBuilder builder(tail);
      auto plan = AsyncH2DPlanOp::create(builder, tail->getLoc(), type,
                                         upload.getInput(),
                                         builder.getI64IntegerAttr(bytes));
      upload.getResult().replaceAllUsesWith(plan.getResult());
      upload.erase();
      return success();
    }

    if (llvm::any_of(chain, [](Operation *op) {
          return isa<D2HOp, ClampUnitOp, ScaleOp, RoundEvenOp, ToUInt8Op>(op);
        })) {
      SmallVector<Operation *> stages;
      int64_t original = -1;
      for (auto *op : chain) {
        if (!isa<D2HOp>(op))
          stages.push_back(op);
        else if (original == -1)
          original = stages.size();
        else
          return markFallback(chain, "d2h_chain");
      }
      if (original < 0 || stages.size() != 5 || !isa<CastOp>(stages[0]) ||
          cast<CastOp>(stages[0]).getPolicy() != NumericPolicy::Exact ||
          !isa<ClampUnitOp>(stages[1]) || !isa<ScaleOp>(stages[2]) ||
          !isa<RoundEvenOp>(stages[3]) || !isa<ToUInt8Op>(stages[4]))
        return markFallback(chain, "d2h_chain");
      Value input = chain.front()->getOperand(0);
      if (!cast<sym::SymbolicTensorType>(input.getType())
               .getElementType()
               .isF16())
        return markFallback(chain, "d2h_source");
      // Exact widening and bounded FP32 products make every boundary
      // transferable. Placement costs and resource limits are caller-specific.
      OpBuilder builder(tail);
      auto plan = D2HPlanOp::create(
          builder, tail->getLoc(), tail->getResult(0).getType(), input,
          cast<ScaleOp>(stages[2]).getFactorAttr(),
          builder.getI64IntegerAttr(original),
          builder.getDenseI64ArrayAttr({0, 1, 2, 3, 4, 5}));
      tail->getResult(0).replaceAllUsesWith(plan.getResult());
      for (auto *op : llvm::reverse(chain))
        op->erase();
      return success();
    }

    if (llvm::any_of(chain,
                     [](Operation *op) { return isa<MaskedFillOp>(op); })) {
      if (chain.size() != 1)
        return markFallback(chain, "masked_fill_chain");
      auto fill = cast<MaskedFillOp>(tail);
      SmallVector<int64_t> reads;
      if (failed(fill.computeReads(reads)))
        return failure();
      OpBuilder builder(tail);
      auto plan = MaskedFillPlanOp::create(
          builder, fill.getLoc(), fill.getResult().getType(), fill.getInput(),
          fill.getMask(), builder.getDenseI64ArrayAttr(reads),
          fill.getBitsAttr());
      fill.getResult().replaceAllUsesWith(plan.getResult());
      fill.erase();
      return success();
    }

    if (llvm::any_of(chain, [](Operation *op) {
          return isa<IndexSelectOp, GatherOp, TakeAlongDimOp, EmbeddingOp>(op);
        })) {
      auto *select = chain.front();
      if (!isa<IndexSelectOp, GatherOp, TakeAlongDimOp, EmbeddingOp>(select) ||
          chain.size() > 2 || (chain.size() == 2 && !isa<CastOp>(tail)))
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
          descriptor(select->getOperand(0).getType()),
          descriptor(select->getOperand(1).getType()),
          descriptor(tail->getResult(0).getType()), policy,
          isa<GatherOp>(select) ? cast<GatherOp>(select).getAxisAttr()
                                : IntegerAttr{},
          isa<TakeAlongDimOp>(select)
              ? cast<TakeAlongDimOp>(select).getAxisAttr()
              : IntegerAttr{},
          isa<EmbeddingOp>(select) ? cast<EmbeddingOp>(select).getAxisAttr()
                                   : IntegerAttr{});
      if (!plan)
        return failure();
      OpBuilder rewriter(tail);
      auto result = rewriter.create<IndexedPlanResultOp>(
          tail->getLoc(), tail->getResult(0).getType(), select->getOperand(0),
          select->getOperand(1), plan);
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
