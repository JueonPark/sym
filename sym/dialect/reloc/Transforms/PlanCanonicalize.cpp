//===- PlanCanonicalize.cpp - Canonicalize folded reloc plans -------------===//
//
// #B5: minimize plans so equivalent chains yield byte-identical serialized
// plans. Inverse-pair elimination is emergent: transpose pairs already
// fold to the identity perm, split/merge pairs collapse via adjacent-axis
// merging, and isPureView then sets no_copy.
//
//===----------------------------------------------------------------------===//

#include "PlanBuilder.h"
#include "RelocUtils.h"
#include "SymDialect.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <string>
#include <utility>

using namespace mlir;
using namespace mlir::reloc;

/// Rebuild an expression bottom-up through sym's simplifier ("constant
/// folding ... no new simplifier", issue #25).
static Attribute resimplify(Attribute expr, MLIRContext *ctx) {
  auto binary = dyn_cast_or_null<sym::BinaryExprAttr>(expr);
  if (!binary)
    return expr;
  return sym::getSimplifiedBinaryExpr(ctx, binary.getOpcode(),
                                      resimplify(binary.getLhs(), ctx),
                                      resimplify(binary.getRhs(), ctx));
}

namespace {
struct CanonAxis {
  Attribute extent;
  Attribute srcStride;
  Attribute dstStride;
};
} // namespace

/// Contiguity on a chosen stride side, via the P1a predicate.
static bool contiguousOn(const CanonAxis &outer, const CanonAxis &inner,
                         bool srcSide, MLIRContext *ctx) {
  Attribute outerStride = srcSide ? outer.srcStride : outer.dstStride;
  Attribute innerStride = srcSide ? inner.srcStride : inner.dstStride;
  auto info = [&](Attribute extent, Attribute stride) {
    return AxisInfoAttr::get(ctx, "t", extent, stride, stride);
  };
  return isContiguousCompatible(info(outer.extent, outerStride),
                                info(inner.extent, innerStride));
}

PlanAttr mlir::reloc::canonicalizePlan(PlanAttr plan, Location loc,
                                       bool allowNoCopy) {
  MLIRContext *ctx = plan.getContext();
  auto simp = [&](Attribute expr) { return resimplify(expr, ctx); };
  auto mul = [&](Attribute lhs, Attribute rhs) {
    return sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Mul, lhs,
                                        rhs);
  };
  auto add = [&](Attribute lhs, Attribute rhs) {
    return sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Add, lhs,
                                        rhs);
  };

  // Constant-fold the src descriptor (never merged).
  SmallVector<Attribute> srcExtents, srcStrides;
  for (Attribute extent : plan.getSrc().getExtents())
    srcExtents.push_back(simp(extent));
  for (Attribute stride : plan.getSrc().getStrides())
    srcStrides.push_back(simp(stride));
  auto src = TensorDescAttr::get(ctx, srcExtents, srcStrides,
                                 simp(plan.getSrc().getOffset()),
                                 plan.getSrc().getElementType());

  // Extract mutable state.
  SmallVector<CanonAxis> axes;
  for (AxisInfoAttr axis : plan.getAxes())
    axes.push_back({simp(axis.getExtent()), simp(axis.getSrcStride()),
                    simp(axis.getDstStride())});
  SmallVector<int64_t> perm(plan.getPerm().asArrayRef().begin(),
                            plan.getPerm().asArrayRef().end());
  SmallVector<PadFillAttr> pads;
  for (PadFillAttr pad : plan.getPadFill())
    pads.push_back(PadFillAttr::get(ctx, pad.getDstAxis(), simp(pad.getLo()),
                                    simp(pad.getHi()), pad.getValue()));
  // Canonical pad order for confluence: equivalent chains padding different
  // axes in opposite call orders emit the same pad_fill entries in
  // different list orders. Sort by dst axis — foldPad keeps at most one
  // entry per axis, so the key is total. Sorted BEFORE the merge loop:
  // its remapping preserves relative order, so sortedness survives.
  llvm::sort(pads, [](PadFillAttr lhs, PadFillAttr rhs) {
    return lhs.getDstAxis() < rhs.getDstAxis();
  });
  SmallVector<AlignmentAttr> alignments(plan.getAlignment().begin(),
                                        plan.getAlignment().end());
  // Same canonical-order treatment for alignments (the builder never emits
  // them, but hand-written plans may carry several — even duplicates on one
  // axis, which the verifier permits, so (axis, bytes) keeps the key total).
  llvm::sort(alignments, [](AlignmentAttr lhs, AlignmentAttr rhs) {
    return std::make_pair(lhs.getAxis(), lhs.getBytes()) <
           std::make_pair(rhs.getAxis(), rhs.getBytes());
  });
  SmallVector<DivisibilityAttr> divisibility;
  for (DivisibilityAttr constraint : plan.getDivisibility()) {
    auto simplified = DivisibilityAttr::get(ctx, simp(constraint.getExpr()),
                                            constraint.getDivisor());
    if (!llvm::is_contained(divisibility, simplified))
      divisibility.push_back(simplified);
  }
  // Confluence requires a canonical constraint order: two equivalent fold
  // chains can emit the same divisibility facts in different emission
  // orders (e.g. splitting one dimension's axis before another's), and
  // canonicalization must still produce attr-equal (and byte-equal, #A4)
  // plans either way. Sort by a deterministic key independent of emission
  // order: the printed expression text, then the divisor.
  llvm::sort(divisibility, [](DivisibilityAttr lhs, DivisibilityAttr rhs) {
    std::string lhsText, rhsText;
    llvm::raw_string_ostream lhsOs(lhsText), rhsOs(rhsText);
    lhs.getExpr().print(lhsOs);
    rhs.getExpr().print(rhsOs);
    if (lhsText != rhsText)
      return lhsText < rhsText;
    return lhs.getDivisor() < rhs.getDivisor();
  });

  // Fold-normal form gate: axis merging needs a permutation inverse and a
  // canonical (elided) row-major dst. Duplicate same-axis pads are
  // verifier-accepted (each entry independently satisfies extent + lo + hi
  // == dst extent) but ill-defined for the fold-normal dst rebuild, which
  // would accumulate ALL of an axis's pads onto its extent; the safe
  // subset preserves them (and the original dst descriptor) instead.
  // Pads are already sorted by dst axis, so duplicates are adjacent.
  bool uniquePadAxes =
      std::adjacent_find(pads.begin(), pads.end(),
                         [](PadFillAttr lhs, PadFillAttr rhs) {
                           return lhs.getDstAxis() == rhs.getDstAxis();
                         }) == pads.end();
  bool foldNormal = plan.getDst().getStrides().empty() &&
                    plan.getInverse().getValue().isPermutation() &&
                    uniquePadAxes;

  if (foldNormal) {
    auto referenced = [&](size_t k) {
      for (PadFillAttr pad : pads)
        if (pad.getDstAxis() == static_cast<int64_t>(k))
          return true;
      for (AlignmentAttr alignment : alignments)
        if (alignment.getAxis() == static_cast<int64_t>(k))
          return true;
      return false;
    };
    // Fixpoint adjacent-axis merging.
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t k = 0; k + 1 < axes.size(); ++k) {
        if (referenced(k) || referenced(k + 1))
          continue;
        if (perm[k + 1] != perm[k] + 1)
          continue; // not view-adjacent
        if (!contiguousOn(axes[k], axes[k + 1], /*srcSide=*/true, ctx) ||
            !contiguousOn(axes[k], axes[k + 1], /*srcSide=*/false, ctx))
          continue;
        axes[k] = {mul(axes[k].extent, axes[k + 1].extent),
                   axes[k + 1].srcStride, axes[k + 1].dstStride};
        axes.erase(axes.begin() + k + 1);
        int64_t removedView = perm[k] + 1;
        perm.erase(perm.begin() + k + 1);
        for (int64_t &view : perm)
          if (view > removedView)
            --view;
        // Guarded above: no pad/alignment ON k or k+1; remap the rest.
        SmallVector<PadFillAttr> remappedPads;
        for (PadFillAttr pad : pads)
          remappedPads.push_back(PadFillAttr::get(
              ctx,
              pad.getDstAxis() > static_cast<int64_t>(k) ? pad.getDstAxis() - 1
                                                         : pad.getDstAxis(),
              pad.getLo(), pad.getHi(), pad.getValue()));
        pads = std::move(remappedPads);
        SmallVector<AlignmentAttr> remappedAlignments;
        for (AlignmentAttr alignment : alignments)
          remappedAlignments.push_back(
              AlignmentAttr::get(ctx,
                                 alignment.getAxis() > static_cast<int64_t>(k)
                                     ? alignment.getAxis() - 1
                                     : alignment.getAxis(),
                                 alignment.getBytes()));
        alignments = std::move(remappedAlignments);
        changed = true;
        break; // indices shifted: restart the scan
      }
    }
  }

  // Rebuild the dst descriptor. Fold-normal form derives dst extents from
  // the (possibly merged) axis extents plus pad widths — the verifier's
  // (extent + lo) + hi association — since the dst descriptor there is
  // regenerated wholesale as canonical row-major. The safe subset
  // (non-fold-normal: explicit dst strides or a non-permutation inverse)
  // must NOT rewrite the dst descriptor beyond re-simplification:
  // recomputing it from axes+pads could silently replace a symbolic dst
  // extent with a different expression and drop the deferred
  // runtime_pad_check that goes with it — exceeding the documented safe
  // subset of "constant folding + renaming + no_copy only".
  SmallVector<Attribute> dstExtents;
  SmallVector<Attribute> dstStrides;
  if (foldNormal) {
    for (auto [k, axis] : llvm::enumerate(axes)) {
      Attribute extent = axis.extent;
      for (PadFillAttr pad : pads)
        if (pad.getDstAxis() == static_cast<int64_t>(k))
          extent = add(add(extent, pad.getLo()), pad.getHi());
      dstExtents.push_back(extent);
    }
    dstStrides = canonicalRowMajorStrides(dstExtents, ctx);
  } else {
    for (Attribute extent : plan.getDst().getExtents())
      dstExtents.push_back(simp(extent));
  }
  SmallVector<Attribute> dstDescStrides;
  if (!plan.getDst().getStrides().empty())
    for (Attribute stride : plan.getDst().getStrides())
      dstDescStrides.push_back(simp(stride));
  auto dst = TensorDescAttr::get(ctx, dstExtents, dstDescStrides,
                                 simp(plan.getDst().getOffset()),
                                 plan.getDst().getElementType());

  Attribute one = sym::ConstantExprAttr::get(ctx, 1);
  SmallVector<AxisInfoAttr> axisAttrs;
  SmallVector<bool> contiguous;
  for (auto [k, axis] : llvm::enumerate(axes)) {
    axisAttrs.push_back(AxisInfoAttr::get(
        ctx, ("d" + Twine(k)).str(), axis.extent, axis.srcStride,
        foldNormal ? dstStrides[k] : axis.dstStride));
    contiguous.push_back(proveEqual(axis.srcStride, one) == Proof::Proven);
  }

  AffineMapAttr inverse = plan.getInverse();
  if (foldNormal) {
    AffineMap forward = AffineMap::getPermutationMap(perm, ctx);
    inverse = AffineMapAttr::get(inversePermutation(forward));
  }

  bool runtimePadCheck = false;
  for (PadFillAttr pad : pads)
    if (provePadRange(pad, axisAttrs, dst) == Proof::Unknown)
      runtimePadCheck = true;

  // no_copy: recomputed from the P1a predicate, never trusted.
  PlanAttr candidate = PlanAttr::get(
      ctx, src, dst, DenseI64ArrayAttr::get(ctx, perm), axisAttrs,
      ArrayRef<PadFillAttr>(pads), ArrayRef<DivisibilityAttr>(divisibility),
      ArrayRef<AlignmentAttr>(alignments),
      DenseBoolArrayAttr::get(ctx, contiguous), /*noCopy=*/false,
      runtimePadCheck, inverse);
  // A contiguous subrange is not proof that the entire source may alias
  // the result. A window has an additional displacement outside the layout.
  bool noCopy = allowNoCopy && isPureView(candidate);

  return PlanAttr::getChecked(
      [&]() { return emitError(loc); }, ctx, src, dst,
      DenseI64ArrayAttr::get(ctx, perm), ArrayRef<AxisInfoAttr>(axisAttrs),
      ArrayRef<PadFillAttr>(pads), ArrayRef<DivisibilityAttr>(divisibility),
      ArrayRef<AlignmentAttr>(alignments),
      DenseBoolArrayAttr::get(ctx, contiguous), noCopy, runtimePadCheck,
      inverse);
}

//===----------------------------------------------------------------------===//
// Typed plans (C2, issue #142)
//===----------------------------------------------------------------------===//

/// Constant-fold a descriptor's expressions.
static TensorDescAttr resimplifyDesc(TensorDescAttr desc, MLIRContext *ctx) {
  SmallVector<Attribute> extents, strides;
  for (Attribute extent : desc.getExtents())
    extents.push_back(resimplify(extent, ctx));
  for (Attribute stride : desc.getStrides())
    strides.push_back(resimplify(stride, ctx));
  return TensorDescAttr::get(ctx, extents, strides,
                             resimplify(desc.getOffset(), ctx),
                             desc.getElementType());
}

TypedPlanAttr mlir::reloc::canonicalizeTypedPlan(TypedPlanAttr plan,
                                                 Location loc) {
  MLIRContext *ctx = plan.getContext();
  PlanAttr layout = canonicalizePlan(plan.getLayout(), loc);
  if (!layout)
    return {};
  // no_copy is recomputed from BOTH the layout and the value program: any
  // value stage moves data, so the flag is false however the index map
  // proves out. isPureView(layout) still answers the layout question.
  if (layout.getNoCopy())
    layout = PlanAttr::get(
        ctx, layout.getSrc(), layout.getDst(), layout.getPerm(),
        layout.getAxes(), layout.getPadFill(), layout.getDivisibility(),
        layout.getAlignment(), layout.getContiguity(), /*noCopy=*/false,
        layout.getRuntimePadCheck(), layout.getInverse());

  // Stages: constant-fold the logical shapes, simplify the channel maps.
  // Nothing is removed: no C1 policy is an identity, f32 -> f16 -> f32 stays
  // lossy, and quantize -> dequantize is not an inverse pair.
  SmallVector<ValueStageAttr> stages;
  for (ValueStageAttr stage : plan.getStages()) {
    SmallVector<Attribute> shape;
    for (Attribute extent : stage.getShape())
      shape.push_back(resimplify(extent, ctx));
    AffineMap channel = stage.getChannel();
    if (channel)
      channel = AffineMap::get(channel.getNumDims(), channel.getNumSymbols(),
                               simplifyAffineExpr(channel.getResult(0),
                                                  channel.getNumDims(),
                                                  channel.getNumSymbols()),
                               ctx);
    stages.push_back(ValueStageAttr::get(
        ctx, stage.getTransform(), stage.getPolicy(), stage.getInputType(),
        stage.getOutputType(), ArrayRef<Attribute>(shape), stage.getScale(),
        stage.getZeroPoint(), stage.getAxis(), channel));
  }

  // Fills: canonical order by dst axis (the layout's pads are sorted the
  // same way); the bits are never touched.
  SmallVector<TypedFillAttr> fills(plan.getFills().begin(),
                                   plan.getFills().end());
  llvm::sort(fills, [](TypedFillAttr lhs, TypedFillAttr rhs) {
    return lhs.getDstAxis() < rhs.getDstAxis();
  });

  return TypedPlanAttr::getChecked(
      [&]() { return emitError(loc); }, ctx,
      resimplifyDesc(plan.getSource(), ctx),
      resimplifyDesc(plan.getResult(), ctx), plan.getSymbols(), layout,
      ArrayRef<ValueStageAttr>(stages), ArrayRef<TypedFillAttr>(fills));
}
