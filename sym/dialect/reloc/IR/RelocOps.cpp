//===- RelocOps.cpp - Reloc dialect operation implementation --------------===//
//
// Assembly, verification, and builders for the reloc op set. Result shapes
// are fully determined by operands and attributes; a shared compute*Type
// helper per op backs both the builder and the verifier.
//
//===----------------------------------------------------------------------===//

#include "RelocDialect.h"
#include "RelocUtils.h"
#include "SymDialect.h"
#include "SymUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::reloc;

namespace {
LogicalResult interleaveLayout(Operation *op, int64_t count, IntegerAttr axis,
                               SmallVectorImpl<int64_t> &tiles,
                               SmallVectorImpl<int64_t> &reads,
                               SmallVectorImpl<int64_t> &writes) {
  auto input = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto output = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  auto elements = staticElementCount(input);
  auto src = input.getShape();
  auto dst = output.getShape();
  if (!elements || !staticElementCount(output) ||
      input.getElementType() != output.getElementType() || count <= 0 ||
      dst.size() != (axis ? src.size() : 1) || dst.size() >= 64)
    return op->emitOpError(
        "expected a positive interleave count and static compatible shapes");
  size_t selected = axis ? axis.getInt() : 0;
  if (selected >= dst.size())
    return op->emitOpError("interleave axis out of range");

  // Splitting j into [j / count, j % count] makes the remainder a
  // zero-stride read. The verified output bounds every write product.
  tiles.resize(dst.size() + 1);
  reads.resize(tiles.size());
  writes.resize(tiles.size());
  int64_t read = 1, write = 1;
  for (size_t i = dst.size(); i-- > 0;) {
    int64_t n =
        axis ? cast<sym::ConstantExprAttr>(src[i]).getValue() : *elements;
    int64_t m = cast<sym::ConstantExprAttr>(dst[i]).getValue();
    if (m % n || m / n != (i == selected ? count : 1))
      return op->emitOpError("interleave result disagrees with count or axis");
    if (i == selected) {
      tiles[i + 1] = count;
      reads[i + 1] = 0;
      writes[i + 1] = write;
      write *= count;
    }
    size_t pos = i > selected ? i + 1 : i;
    tiles[pos] = n;
    reads[pos] = read;
    writes[pos] = write;
    read *= n;
    write *= n;
  }
  return success();
}

LogicalResult broadcastLayout(Operation *op, SmallVectorImpl<int64_t> &reads,
                              SmallVectorImpl<int64_t> &writes,
                              SmallVectorImpl<int64_t> *tiles = nullptr) {
  auto input = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto output = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  auto src = input.getShape();
  auto dst = output.getShape();
  if (!staticElementCount(input) || !staticElementCount(output) ||
      input.getElementType() != output.getElementType() ||
      src.size() > dst.size() || dst.size() > 64)
    return op->emitOpError(
        "expected static positive broadcast shapes of the same dtype");
  auto repeat = dyn_cast<RepeatOp>(op);
  if (repeat && repeat.getFactors().size() != dst.size())
    return op->emitOpError("expected one repeat factor per result dimension");
  const size_t leading = dst.size() - src.size();
  int64_t read = 1, write = 1;
  for (size_t i = dst.size(); i-- > 0;) {
    int64_t n = i < leading
                    ? 1
                    : cast<sym::ConstantExprAttr>(src[i - leading]).getValue();
    int64_t m = cast<sym::ConstantExprAttr>(dst[i]).getValue();
    if (tiles) {
      // Compare by division so even a malformed factor cannot overflow.
      if (m % n || (repeat && repeat.getFactors()[i] != m / n))
        return op->emitOpError(
            "expected positive repeat factors matching the result");
      // In row-major order the inner coordinate is exactly i % n.
      // Elide trivial splits to preserve rank for unit factors and axes.
      if (n > 1 && n != m) {
        tiles->push_back(n);
        reads.push_back(read);
        writes.push_back(write);
      }
      tiles->push_back(m / n > 1 ? m / n : n);
    } else if (n != m && n != 1) {
      return op->emitOpError("only singleton dimensions may expand");
    }
    reads.push_back(n == m ? read : 0);
    writes.push_back(n == m ? write : write * n);
    read *= n;
    write *= m;
  }
  if (tiles) {
    if (tiles->size() > 64)
      return op->emitOpError("expected at most 64 tile dimensions");
    std::reverse(tiles->begin(), tiles->end());
  }
  std::reverse(reads.begin(), reads.end());
  std::reverse(writes.begin(), writes.end());
  return success();
}
} // namespace

static LogicalResult verifyUpload(Operation *op) {
  auto src = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto elements = staticElementCount(src);
  auto type = src.getElementType();
  if (!elements || src.getShape().empty() || src.getShape().size() > 64 ||
      src != op->getResult(0).getType() ||
      !(type.isF16() || type.isBF16() || type.isF32() ||
        type.isSignlessInteger(8)))
    return op->emitOpError(
        "expected an identical static FP16, BF16, FP32 or i8 tensor");
  int64_t width = type.getIntOrFloatBitWidth() / 8;
  if (*elements > INT64_MAX / width)
    return op->emitOpError("upload byte count overflows i64");
  if (auto plan = dyn_cast<AsyncH2DPlanOp>(op))
    if (plan.getBytesAttr().getInt() != *elements * width)
      return op->emitOpError("incorrect upload byte count");
  return success();
}

LogicalResult AsyncH2DOp::verify() { return verifyUpload(*this); }
LogicalResult AsyncH2DPlanOp::verify() { return verifyUpload(*this); }

static LogicalResult checkByteStage(Operation *op) {
  auto src = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto dst = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  if (!staticElementCount(src) || src.getShape().size() > 64 ||
      src.getShape() != dst.getShape())
    return op->emitOpError("expected identical positive static shapes");
  auto from = src.getElementType(), to = dst.getElementType();
  if (isa<D2HOp>(op)) {
    if (src != dst ||
        !(from.isF16() || from.isF32() || from.isSignlessInteger(8)))
      return op->emitOpError("expected a dtype-preserving download");
  } else {
    bool plan = isa<D2HPlanOp>(op);
    if (!(plan ? from.isF16() : from.isF32()) ||
        !((plan || isa<ToUInt8Op>(op)) ? to.isSignlessInteger(8) : to.isF32()))
      return op->emitOpError("incorrect byte conversion stage types");
  }
  return success();
}

LogicalResult D2HOp::verify() { return checkByteStage(*this); }
LogicalResult ClampUnitOp::verify() { return checkByteStage(*this); }
LogicalResult RoundEvenOp::verify() { return checkByteStage(*this); }
LogicalResult ToUInt8Op::verify() { return checkByteStage(*this); }
LogicalResult ScaleOp::verify() {
  if (getFactorAttr().getInt() < 1 || getFactorAttr().getInt() > 255)
    return emitOpError("expected an integer scale in [1, 255]");
  return checkByteStage(*this);
}

LogicalResult D2HPlanOp::verify() {
  if (failed(checkByteStage(*this)))
    return failure();
  if (getFactorAttr().getInt() < 1 || getFactorAttr().getInt() > 255 ||
      getOriginal() > 5 || getCuts() != ArrayRef<int64_t>({0, 1, 2, 3, 4, 5}))
    return emitOpError("invalid scale or transfer cuts");
  auto elements =
      *staticElementCount(cast<sym::SymbolicTensorType>(getInput().getType()));
  if (elements > INT64_MAX / 4)
    return emitOpError("FP32 intermediate byte count overflows i64");
  return success();
}

static LogicalResult maskReads(Operation *op, int64_t bits,
                               SmallVectorImpl<int64_t> &reads) {
  auto source = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto mask = cast<sym::SymbolicTensorType>(op->getOperand(1).getType());
  auto shape = source.getShape(), predicate = mask.getShape();
  auto element = source.getElementType();
  if (source != op->getResult(0).getType() || !staticElementCount(source) ||
      shape.size() > 64 || !(element.isF16() || element.isF32()))
    return op->emitOpError(
        "expected identical positive static f16 or f32 input and result");
  if (bits < 0 || !llvm::isUIntN(element.getIntOrFloatBitWidth(), bits))
    return op->emitOpError("fill bits exceed the element width");
  if (!mask.getElementType().isSignlessInteger(1) || predicate.empty() ||
      predicate.size() > shape.size())
    return op->emitOpError(
        "expected a positive-rank i1 mask fitting the source rank");
  reads.assign(shape.size(), 0);
  int64_t stride = 1;
  for (size_t j = predicate.size(); j-- > 0;) {
    size_t i = shape.size() - predicate.size() + j;
    auto extent = dyn_cast<sym::ConstantExprAttr>(predicate[j]);
    if (!extent || (extent.getValue() != 1 && predicate[j] != shape[i]))
      return op->emitOpError("mask cannot broadcast to source shape");
    if (extent.getValue() != 1)
      reads[i] = stride;
    stride *= extent.getValue(); // Bounded by the checked source count.
  }
  return success();
}

LogicalResult MaskedFillOp::computeReads(SmallVectorImpl<int64_t> &reads) {
  return maskReads(*this, getBitsAttr().getInt(), reads);
}

LogicalResult MaskedFillOp::verify() {
  SmallVector<int64_t> reads;
  return computeReads(reads);
}

LogicalResult MaskedFillPlanOp::verify() {
  SmallVector<int64_t> reads;
  if (failed(maskReads(*this, getBitsAttr().getInt(), reads)))
    return failure();
  if (getReads() != ArrayRef<int64_t>(reads))
    return emitOpError("host mask strides disagree with broadcast");
  return success();
}

LogicalResult BroadcastOp::computeStrides(SmallVectorImpl<int64_t> &reads,
                                          SmallVectorImpl<int64_t> &writes) {
  return broadcastLayout(*this, reads, writes);
}

LogicalResult BroadcastOp::verify() {
  SmallVector<int64_t> reads, writes;
  return computeStrides(reads, writes);
}

LogicalResult RepeatOp::computeTiles(SmallVectorImpl<int64_t> &tiles,
                                     SmallVectorImpl<int64_t> &reads,
                                     SmallVectorImpl<int64_t> &writes) {
  return broadcastLayout(*this, reads, writes, &tiles);
}

LogicalResult RepeatOp::verify() {
  SmallVector<int64_t> tiles, reads, writes;
  return computeTiles(tiles, reads, writes);
}

LogicalResult
RepeatInterleaveOp::computeTiles(SmallVectorImpl<int64_t> &tiles,
                                 SmallVectorImpl<int64_t> &reads,
                                 SmallVectorImpl<int64_t> &writes) {
  return interleaveLayout(*this, getCountAttr().getInt(), getAxisAttr(), tiles,
                          reads, writes);
}

LogicalResult RepeatInterleaveOp::verify() {
  SmallVector<int64_t> tiles, reads, writes;
  return computeTiles(tiles, reads, writes);
}

LogicalResult BroadcastCopyOp::verify() {
  SmallVector<int64_t> tiles, reads, writes;
  if (auto count = getInterleaveAttr()) {
    if (!getTilesAttr())
      return emitOpError("interleave requires explicit tile axes");
    if (failed(interleaveLayout(*this, count.getInt(), getAxisAttr(), tiles,
                                reads, writes)))
      return failure();
  } else {
    if (getAxisAttr())
      return emitOpError("axis requires interleave");
    if (failed(broadcastLayout(*this, reads, writes,
                               getTilesAttr() ? &tiles : nullptr)))
      return failure();
  }
  if (getTilesAttr() && getTilesAttr().asArrayRef() != ArrayRef<int64_t>(tiles))
    return emitOpError("expected tile axes matching source periods");
  if (getReads() != ArrayRef<int64_t>(reads) ||
      getWrites() != ArrayRef<int64_t>(writes))
    return emitOpError(
        "expected singleton reads and non-overlapping dense writes");
  return success();
}

namespace {
LogicalResult unbindLayout(Operation *op, ArrayRef<int64_t> order,
                           uint64_t axis, SmallVectorImpl<int64_t> &strides,
                           SmallVectorImpl<int64_t> &offsets) {
  auto input = cast<sym::SymbolicTensorType>(op->getOperand(0).getType());
  auto shape = input.getShape();
  if (!staticElementCount(input) || shape.size() < 2 ||
      order.size() != shape.size() || axis >= order.size())
    return op->emitOpError(
        "expected a static positive backing and valid unbind axis");
  SmallVector<int64_t> dense(shape.size());
  int64_t stride = 1;
  for (size_t i = shape.size(); i-- > 0;) {
    dense[i] = stride;
    stride *= cast<sym::ConstantExprAttr>(shape[i]).getValue();
  }
  SmallVector<Attribute> resultShape;
  SmallVector<bool> seen(shape.size(), false);
  for (auto [i, dim] : llvm::enumerate(order)) {
    if (dim < 0 || static_cast<size_t>(dim) >= shape.size() || seen[dim])
      return op->emitOpError("expected a permutation of backing axes");
    seen[dim] = true;
    if (i != axis) {
      resultShape.push_back(shape[dim]);
      strides.push_back(dense[dim]);
    }
  }
  const auto fixed = order[axis];
  if (cast<sym::ConstantExprAttr>(shape[fixed]).getValue() !=
      static_cast<int64_t>(op->getNumResults()))
    return op->emitOpError("expected one view per unbound coordinate");
  for (auto [i, type] : llvm::enumerate(op->getResultTypes())) {
    auto view = cast<sym::SymbolicTensorType>(type);
    if (view.getShape() != ArrayRef<Attribute>(resultShape) ||
        view.getElementType() != input.getElementType())
      return op->emitOpError("unbind view shape or dtype mismatch");
    offsets.push_back(static_cast<int64_t>(i) * dense[fixed]);
  }
  return success();
}
} // namespace

LogicalResult UnbindOp::computeViews(SmallVectorImpl<int64_t> &strides,
                                     SmallVectorImpl<int64_t> &offsets) {
  return unbindLayout(*this, getOrder(), getAxis(), strides, offsets);
}

LogicalResult UnbindOp::verify() {
  SmallVector<int64_t> strides, offsets;
  return computeViews(strides, offsets);
}

LogicalResult UnbindViewsOp::verify() {
  SmallVector<int64_t> strides, offsets;
  if (failed(unbindLayout(*this, getOrder(), getAxis(), strides, offsets)))
    return failure();
  if (getStrides() != ArrayRef<int64_t>(strides) ||
      getOffsets() != ArrayRef<int64_t>(offsets))
    return emitOpError("unbind map disagrees with fixed coordinates");
  return success();
}

LogicalResult SplitOp::verify() {
  auto input = cast<sym::SymbolicTensorType>(getInput().getType());
  auto shape = input.getShape();
  if (!staticElementCount(input) || getAxis() >= shape.size())
    return emitOpError("expected a bounded static input and valid split axis");
  int64_t remaining = cast<sym::ConstantExprAttr>(shape[getAxis()]).getValue();
  for (int64_t size : getSizes()) {
    if (size < 0 || size > remaining)
      return emitOpError("split size outside remaining extent");
    remaining -= size;
  }
  if (remaining)
    return emitOpError("split sizes must cover the axis");
  if (getPieces().empty() || getPieces().size() != getOutputs().size())
    return emitOpError("expected one result per selected piece");
  for (auto [piece, output] : llvm::zip_equal(getPieces(), getOutputs())) {
    if (piece < 0 || static_cast<size_t>(piece) >= getSizes().size() ||
        !getSizes()[piece])
      return emitOpError("expected a valid nonempty split piece");
    auto result = cast<sym::SymbolicTensorType>(output.getType());
    if (result.getElementType() != input.getElementType() ||
        result.getShape().size() != shape.size())
      return emitOpError("split must preserve rank and element type");
    for (auto [i, dim] : llvm::enumerate(shape)) {
      Attribute expected =
          i == getAxis()
              ? sym::ConstantExprAttr::get(getContext(), getSizes()[piece])
              : dim;
      if (expected != result.getShape()[i])
        return emitOpError("split result shape mismatch");
    }
  }
  return success();
}

LogicalResult WindowOp::verify() {
  auto input = cast<sym::SymbolicTensorType>(getInput().getType());
  auto result = cast<sym::SymbolicTensorType>(getResult().getType());
  auto shape = input.getShape();
  int64_t axis = getAxis(), start = getStart(), count = getCount(),
          step = getStep();
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    return emitOpError("window axis out of range");
  if (start < 0 || count <= 0 || step <= 0)
    return emitOpError(
        "expected nonnegative start and positive count and step");
  int64_t distance, last;
  if (llvm::MulOverflow(count - 1, step, distance) ||
      llvm::AddOverflow(start, distance, last))
    return emitOpError("last window index overflows i64");
  if (auto extent = dyn_cast<sym::ConstantExprAttr>(shape[axis]);
      extent && last >= extent.getValue())
    return emitOpError("last window index is outside the selected dimension");
  if (input.getElementType() != result.getElementType() ||
      shape.size() != result.getShape().size())
    return emitOpError("window must preserve rank and element type");
  for (auto [i, dim] : llvm::enumerate(shape)) {
    Attribute expected = i == static_cast<size_t>(axis)
                             ? sym::ConstantExprAttr::get(getContext(), count)
                             : dim;
    if (proveEqual(expected, result.getShape()[i]) != Proof::Proven)
      return emitOpError() << "window result extent mismatch at axis " << i;
  }
  return success();
}

namespace {
std::optional<int64_t> constantSize(Attribute expr) {
  if (auto c = dyn_cast<sym::ConstantExprAttr>(expr))
    return c.getValue();
  return std::nullopt;
}
} // namespace

static LogicalResult verifyCopies(Operation *op, ArrayRef<int64_t> origins,
                                  SmallVectorImpl<int64_t> &offsets) {
  auto dst = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  auto dims = dst.getShape();
  auto count = staticElementCount(dst);
  if (!count || dims.size() < 2 || op->getNumOperands() < 2 ||
      op->getOperand(0).getType() != dst ||
      origins.size() != 3ULL * (op->getNumOperands() - 1))
    return op->emitOpError(
        "expected a static initial tensor and one origin per copy");

  int64_t width = *constantSize(dims.back());
  int64_t height = *constantSize(dims[dims.size() - 2]);
  int64_t planes = *count / width / height;
  int64_t bytes = dst.getElementType().getIntOrFloatBitWidth() / 8;
  struct Box {
    int64_t plane, y, x, depth, h, w;
  };
  SmallVector<Box> boxes;
  for (auto [i, input] : llvm::enumerate(op->getOperands().drop_front())) {
    auto src = cast<sym::SymbolicTensorType>(input.getType());
    auto shape = src.getShape();
    auto elements = staticElementCount(src);
    if (!elements || src.getElementType() != dst.getElementType() ||
        shape.size() < 2 || shape.size() > dims.size())
      return op->emitOpError("incompatible copy rank or element type");
    int64_t w = *constantSize(shape.back()),
            h = *constantSize(shape[shape.size() - 2]);
    int64_t depth = *elements / w / h;
    int64_t p = origins[3 * i], y = origins[3 * i + 1], x = origins[3 * i + 2];
    if (p < 0 || y < 0 || x < 0 || p > planes - depth || y > height - h ||
        x > width - w)
      return op->emitOpError("copy rectangle outside destination");
    for (auto b : boxes)
      if (p < b.plane + b.depth && b.plane < p + depth && y < b.y + b.h &&
          b.y < y + h && x < b.x + b.w && b.x < x + w)
        return op->emitOpError("copy rectangles overlap");
    boxes.push_back({p, y, x, depth, h, w});
    // Bounded by the verified destination byte footprint.
    offsets.push_back(((p * height + y) * width + x) * bytes);
  }
  return success();
}

LogicalResult CopyRegionsOp::getByteOffsets(SmallVectorImpl<int64_t> &offsets) {
  return verifyCopies(*this, getOrigins(), offsets);
}

LogicalResult CopyRegionsOp::verify() {
  SmallVector<int64_t> offsets;
  return getByteOffsets(offsets);
}

LogicalResult CopyPlanOp::verify() {
  SmallVector<int64_t> offsets;
  if (failed(verifyCopies(*this, getOrigins(), offsets)))
    return failure();
  if (getOffsets() != ArrayRef(offsets))
    return emitOpError("copy byte offsets disagree with origins");
  for (Value input : getInputs()) {
    auto plan = input.getDefiningOp<WindowPlanResultOp>();
    if (!plan || !input.hasOneUse() || plan.getBase() != 0 ||
        !isa<PlanAttr>(plan.getPlan()))
      return emitOpError("expected non-escaping, undisplaced copy inputs");
  }
  return success();
}

static LogicalResult verifyConcat(Operation *op, int64_t axis,
                                  SmallVectorImpl<int64_t> &offsets) {
  auto result = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  auto shape = result.getShape();
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    return op->emitOpError("expected a normalized concat axis");
  if (op->getNumOperands() < 2 || !staticElementCount(result))
    return op->emitOpError(
        "expected bounded static concat with multiple inputs");
  // The checked output footprint bounds the suffix product and each prefix.
  int64_t unit = result.getElementType().getIntOrFloatBitWidth() / 8;
  for (auto dim : shape.drop_front(axis + 1))
    unit *= *constantSize(dim);
  int64_t extent = *constantSize(shape[axis]), prefix = 0;
  for (Value input : op->getOperands()) {
    auto type = cast<sym::SymbolicTensorType>(input.getType());
    auto dims = type.getShape();
    if (!staticElementCount(type) ||
        type.getElementType() != result.getElementType() ||
        dims.size() != shape.size() ||
        dims.take_front(axis) != shape.take_front(axis) ||
        dims.drop_front(axis + 1) != shape.drop_front(axis + 1))
      return op->emitOpError("incompatible concat shape or element type");
    int64_t length = *constantSize(dims[axis]);
    if (length > extent - prefix)
      return op->emitOpError("concat segment exceeds the output");
    offsets.push_back(prefix * unit);
    prefix += length;
  }
  if (prefix != extent)
    return op->emitOpError("concat segments must cover every row");
  return success();
}

LogicalResult ConcatOp::verify() {
  SmallVector<int64_t> offsets;
  return getRowOffsets(offsets);
}

LogicalResult ConcatOp::getRowOffsets(SmallVectorImpl<int64_t> &offsets) {
  return verifyConcat(*this, getAxis(), offsets);
}

LogicalResult ConcatPlanOp::verify() {
  SmallVector<int64_t> offsets;
  if (failed(verifyConcat(*this, getAxis(), offsets)))
    return failure();
  if (getOffsets() != ArrayRef(offsets))
    return emitOpError("concat byte offsets must partition each row in order");
  for (Value input : getInputs()) {
    auto plan = input.getDefiningOp<WindowPlanResultOp>();
    if (!plan || !input.hasOneUse() || plan.getBase() != 0 ||
        !isa<PlanAttr>(plan.getPlan()))
      return emitOpError("expected non-escaping, undisplaced layout plans");
  }
  return success();
}

static LogicalResult verifyBatch(Operation *op) {
  auto batch = cast<sym::SymbolicTensorType>(op->getResult(0).getType());
  auto dims = batch.getShape();
  if (op->getNumOperands() == 0 || !staticElementCount(batch) ||
      dims.size() < 2 || constantSize(dims.front()) != op->getNumOperands())
    return op->emitOpError("expected bounded batch with one slot per input");
  for (auto value : op->getOperands()) {
    auto input = cast<sym::SymbolicTensorType>(value.getType());
    if (input.getShape() != dims.drop_front() ||
        input.getElementType() != batch.getElementType())
      return op->emitOpError("slot shape or dtype differs from the batch");
  }
  return success();
}

LogicalResult StackOp::verify() {
  if (getAxis() != 0)
    return emitOpError("requires normalized leading axis");
  return verifyBatch(*this);
}

LogicalResult StackPlanOp::verify() {
  if (failed(verifyBatch(*this)))
    return failure();
  if (getOffsets().size() != getNumOperands())
    return emitOpError("expected one byte offset per slot");
  auto batch = cast<sym::SymbolicTensorType>(getResult().getType());
  int64_t bytes = *staticElementCount(batch) *
                  (batch.getElementType().getIntOrFloatBitWidth() / 8);
  int64_t width = bytes / getNumOperands();
  for (auto [i, input] : llvm::enumerate(getInputs())) {
    auto plan = input.getDefiningOp<WindowPlanResultOp>();
    if (!plan || !input.hasOneUse() || plan.getBase() != 0 ||
        !isa<PlanAttr>(plan.getPlan()))
      return emitOpError("expected non-escaping, undisplaced layout plans");
    if (getOffsets()[i] != static_cast<int64_t>(i) * width)
      return emitOpError(
          "slots must cover the batch in order without gaps or overlap");
  }
  return success();
}

LogicalResult WindowPlanResultOp::verify() {
  auto typed = dyn_cast<TypedPlanAttr>(getPlan());
  auto layout = typed ? typed.getLayout() : dyn_cast<PlanAttr>(getPlan());
  if (!layout)
    return emitOpError("expected a layout or typed plan");
  auto input = cast<sym::SymbolicTensorType>(getInput().getType());
  auto output = cast<sym::SymbolicTensorType>(getResult().getType());
  auto src = layout.getSrc(), dst = layout.getDst();
  if (layout.getAxes().empty() || src.getExtents() != input.getShape() ||
      (!typed && src.getElementType() != dst.getElementType()) ||
      (dst.getExtents().size() == output.getShape().size() &&
       dst.getExtents() != output.getShape()) ||
      src.getElementType() != input.getElementType() ||
      dst.getElementType() != output.getElementType() ||
      (typed && (typed.getSource() != src ||
                 typed.getResult().getExtents() != output.getShape())))
    return emitOpError("window descriptors disagree with the tensor types");
  auto dense = [](TensorDescAttr desc) {
    return desc.getStrides().empty() && constantSize(desc.getOffset()) == 0;
  };
  if (!dense(src) || !dense(dst) || (typed && !dense(typed.getResult())) ||
      layout.getNoCopy() || !layout.getInverse().getValue().isPermutation())
    return emitOpError("expected a materialized window with dense endpoints");
  int64_t last = getBase();
  if (last < 0)
    return emitOpError("negative window base");
  auto inputs = staticElementCount(input);
  auto outputs = staticElementCount(output);
  if (!inputs || !outputs)
    return emitOpError("expected bounded static window tensors");

  // Include only valid coordinates in the read span. Verify every write,
  // including the fill cells, against the canonical dense result layout.
  SmallVector<int64_t> padding(layout.getAxes().size(), 0);
  SmallVector<bool> padded(padding.size(), false);
  for (auto pad : layout.getPadFill()) {
    if (pad.getValue() != layout.getPadFill().front().getValue())
      return emitOpError("window fill values disagree at shared corners");
    auto lo = constantSize(pad.getLo()), hi = constantSize(pad.getHi());
    auto axis = pad.getDstAxis();
    if (padded[axis] || !lo || !hi || *lo < 0 || *hi < 0 ||
        llvm::AddOverflow(*lo, *hi, padding[axis]))
      return emitOpError("expected a single bounded pad per window axis");
    padded[axis] = true;
  }
  int64_t writes = 1;
  for (size_t i = layout.getAxes().size(); i-- > 0;) {
    AxisInfoAttr axis = layout.getAxes()[i];
    auto extent = constantSize(axis.getExtent());
    auto stride = constantSize(axis.getSrcStride());
    int64_t delta, width;
    if (!extent || *extent < 1 || !stride || *stride < 1 ||
        llvm::MulOverflow(*extent - 1, *stride, delta) ||
        llvm::AddOverflow(last, delta, last) || last >= *inputs)
      return emitOpError("window read exceeds the source allocation");
    if (llvm::AddOverflow(*extent, padding[i], width) ||
        constantSize(dst.getExtents()[i]) != width ||
        constantSize(axis.getDstStride()) != writes ||
        llvm::MulOverflow(writes, width, writes))
      return emitOpError("cannot prove dense disjoint window writes");
  }
  if (writes != *outputs)
    return emitOpError("window write count disagrees with the result");
  return success();
}

static TensorDescAttr indexedDescriptor(Type type) {
  auto tensor = cast<sym::SymbolicTensorType>(type);
  return TensorDescAttr::get(type.getContext(), tensor.getShape(), {},
                             sym::ConstantExprAttr::get(type.getContext(), 0),
                             tensor.getElementType());
}

LogicalResult GatherOp::verify() {
  auto source = indexedDescriptor(getInput().getType());
  auto result = indexedDescriptor(getResult().getType());
  if (source.getElementType() != result.getElementType())
    return emitOpError("gather must preserve element type");
  return IndexedPlanAttr::verify([&] { return emitOpError(); }, source,
                                 indexedDescriptor(getIndices().getType()),
                                 result, "exact", getAxisAttr(), {}, {});
}

LogicalResult TakeAlongDimOp::verify() {
  auto source = indexedDescriptor(getInput().getType());
  auto result = indexedDescriptor(getResult().getType());
  if (source.getElementType() != result.getElementType())
    return emitOpError("take_along_dim must preserve element type");
  return IndexedPlanAttr::verify([&] { return emitOpError(); }, source,
                                 indexedDescriptor(getIndices().getType()),
                                 result, "exact", {}, getAxisAttr(), {});
}

LogicalResult EmbeddingOp::verify() {
  auto source = indexedDescriptor(getInput().getType());
  auto result = indexedDescriptor(getResult().getType());
  if (source.getElementType() != result.getElementType())
    return emitOpError("embedding must preserve element type");
  return IndexedPlanAttr::verify([&] { return emitOpError(); }, source,
                                 indexedDescriptor(getIndices().getType()),
                                 result, "exact", {}, {}, getAxisAttr());
}

LogicalResult IndexSelectOp::verify() {
  if (getAxis() != 0)
    return emitOpError("only dimension 0 is supported");
  auto source = indexedDescriptor(getInput().getType());
  auto result = indexedDescriptor(getResult().getType());
  if (source.getElementType() != result.getElementType())
    return emitOpError("index_select must preserve element type");
  return IndexedPlanAttr::verify([&] { return emitOpError(); }, source,
                                 indexedDescriptor(getIndices().getType()),
                                 result, "exact", {}, {}, {});
}

LogicalResult IndexedPlanResultOp::verify() {
  auto plan = getPlan();
  for (auto pair : {std::make_pair(getInput().getType(), plan.getSource()),
                    std::make_pair(getIndices().getType(), plan.getIndices()),
                    std::make_pair(getResult().getType(), plan.getResult())}) {
    auto tensor = cast<sym::SymbolicTensorType>(pair.first);
    if (tensor.getElementType() != pair.second.getElementType() ||
        tensor.getShape() != pair.second.getExtents())
      return emitOpError(
          "operand/result type disagrees with indexed plan descriptor");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

/// Parse the trailing `:` input-type `->` result-type of every reloc op.
static ParseResult parseOpTypes(OpAsmParser &parser, Type &inputType,
                                Type &resultType) {
  return failure(parser.parseColon() || parser.parseType(inputType) ||
                 parser.parseArrow() || parser.parseType(resultType));
}

static void printOpTypes(OpAsmPrinter &printer, Type inputType,
                         Type resultType) {
  printer << " : " << inputType << " -> " << resultType;
}

//===----------------------------------------------------------------------===//
// TransposeOp
//===----------------------------------------------------------------------===//

/// Result type of transposing `input` by `perm`: dim k = input dim perm[k].
/// Requires `perm` to be a valid permutation of the input rank.
static sym::SymbolicTensorType
computeTransposedType(sym::SymbolicTensorType input, ArrayRef<int64_t> perm) {
  assert(perm.size() == input.getShape().size() && "perm size must match rank");
  SmallVector<Attribute> shape;
  shape.reserve(perm.size());
  for (int64_t source : perm) {
    assert(source >= 0 &&
           source < static_cast<int64_t>(input.getShape().size()) &&
           "perm entry out of range");
    shape.push_back(input.getShape()[source]);
  }
  return sym::SymbolicTensorType::get(input.getContext(), shape,
                                      input.getElementType());
}

void TransposeOp::build(OpBuilder &builder, OperationState &state, Value input,
                        ArrayRef<int64_t> perm) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  build(builder, state, computeTransposedType(inputType, perm), input,
        builder.getDenseI64ArrayAttr(perm));
}

ParseResult TransposeOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  SmallVector<int64_t> perm;
  if (parser.parseOperand(input) || parser.parseKeyword("perm") ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       int64_t value;
                                       if (parser.parseInteger(value))
                                         return failure();
                                       perm.push_back(value);
                                       return success();
                                     }))
    return failure();
  result.addAttribute(getPermAttrName(result.name),
                      parser.getBuilder().getDenseI64ArrayAttr(perm));
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void TransposeOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " perm [";
  llvm::interleaveComma(getPerm(), printer);
  printer << "]";
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{getPermAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult TransposeOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  ArrayRef<int64_t> perm = getPerm();
  size_t rank = inputType.getShape().size();

  if (perm.size() != rank)
    return emitOpError() << "perm size (" << perm.size()
                         << ") must match operand rank (" << rank << ")";
  SmallVector<bool> seen(rank, false);
  for (int64_t value : perm) {
    if (value < 0 || value >= static_cast<int64_t>(rank) || seen[value])
      return emitOpError() << "perm is not a permutation of [0, " << rank
                           << ")";
    seen[value] = true;
  }
  if (resultType.getShape().size() != rank)
    return emitOpError() << "result rank (" << resultType.getShape().size()
                         << ") must match operand rank (" << rank << ")";
  for (size_t k = 0; k < rank; ++k)
    if (!sym::UnificationSolver::areLogicallyEqual(
            resultType.getShape()[k], inputType.getShape()[perm[k]]))
      return emitOpError() << "result dimension " << k
                           << " must equal operand dimension " << perm[k]
                           << ", but got " << resultType.getShape()[k] << " vs "
                           << inputType.getShape()[perm[k]];
  if (resultType.getElementType() != inputType.getElementType())
    return emitOpError() << "result element type must match operand element "
                            "type";
  return success();
}

//===----------------------------------------------------------------------===//
// ReshapeOp
//===----------------------------------------------------------------------===//

/// Product of a symbolic shape's dims, parse-style simplified.
static Attribute shapeProduct(ArrayRef<Attribute> shape, MLIRContext *ctx) {
  Attribute product = sym::ConstantExprAttr::get(ctx, 1);
  for (Attribute dim : shape)
    product = sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Mul,
                                           product, dim);
  return product;
}

void ReshapeOp::build(OpBuilder &builder, OperationState &state, Value input,
                      ArrayRef<Attribute> targetShape) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  auto resultType = sym::SymbolicTensorType::get(
      builder.getContext(), targetShape, inputType.getElementType());
  build(builder, state, resultType, input, builder.getArrayAttr(targetShape));
}

ParseResult ReshapeOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  SmallVector<Attribute> targetShape;
  if (parser.parseOperand(input) || parser.parseKeyword("to") ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       Attribute dim = parseSymExpr(parser);
                                       if (!dim)
                                         return failure();
                                       targetShape.push_back(dim);
                                       return success();
                                     }))
    return failure();
  result.addAttribute(getTargetShapeAttrName(result.name),
                      parser.getBuilder().getArrayAttr(targetShape));
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void ReshapeOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " to [";
  llvm::interleaveComma(getTargetShape(), printer,
                        [&](Attribute dim) { printSymExpr(printer, dim); });
  printer << "]";
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{getTargetShapeAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult ReshapeOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  ArrayRef<Attribute> target = getTargetShape().getValue();

  for (auto [index, dim] : llvm::enumerate(target))
    if (!isSymExpr(dim))
      return emitOpError() << "target_shape entry " << index
                           << " must be a sym expression, but got: " << dim;
  if (resultType.getShape().size() != target.size())
    return emitOpError() << "result rank (" << resultType.getShape().size()
                         << ") must match target_shape size (" << target.size()
                         << ")";
  for (size_t k = 0; k < target.size(); ++k)
    if (!sym::UnificationSolver::areLogicallyEqual(resultType.getShape()[k],
                                                   target[k]))
      return emitOpError() << "result dimension " << k
                           << " must equal target_shape entry " << k;
  if (resultType.getElementType() != inputType.getElementType())
    return emitOpError() << "result element type must match operand element "
                            "type";

  // Element-count consistency: reject only provable changes.
  MLIRContext *ctx = getContext();
  Attribute inputCount = shapeProduct(inputType.getShape(), ctx);
  Attribute targetCount = shapeProduct(target, ctx);
  if (proveEqual(inputCount, targetCount) == Proof::Disproven)
    return emitOpError() << "element count provably changes: operand has "
                         << inputCount << " elements, target has "
                         << targetCount;
  return success();
}

//===----------------------------------------------------------------------===//
// PadOp
//===----------------------------------------------------------------------===//

/// The padded dimension: (dim + lo) + hi, parse-style simplified — the same
/// association order the plan verifier uses, so canonical forms match.
static Attribute paddedDim(Attribute dim, Attribute lo, Attribute hi,
                           MLIRContext *ctx) {
  return sym::getSimplifiedBinaryExpr(
      ctx, sym::SymbolicExprOp::Add,
      sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Add, dim, lo), hi);
}

void PadOp::build(OpBuilder &builder, OperationState &state, Value input,
                  int64_t axis, Attribute lo, Attribute hi, TypedAttr value) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  SmallVector<Attribute> shape(inputType.getShape());
  assert(axis >= 0 && axis < static_cast<int64_t>(shape.size()) &&
         "pad axis out of range");
  shape[axis] = paddedDim(shape[axis], lo, hi, builder.getContext());
  auto resultType = sym::SymbolicTensorType::get(builder.getContext(), shape,
                                                 inputType.getElementType());
  build(builder, state, resultType, input, builder.getI64IntegerAttr(axis), lo,
        hi, value);
}

ParseResult PadOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  int64_t axis;
  if (parser.parseOperand(input) || parser.parseKeyword("axis") ||
      parser.parseInteger(axis))
    return failure();
  result.addAttribute(getAxisAttrName(result.name),
                      parser.getBuilder().getI64IntegerAttr(axis));
  if (parser.parseKeyword("lo"))
    return failure();
  Attribute lo = parseSymExpr(parser);
  if (!lo || parser.parseKeyword("hi"))
    return failure();
  Attribute hi = parseSymExpr(parser);
  if (!hi)
    return failure();
  result.addAttribute(getLoAttrName(result.name), lo);
  result.addAttribute(getHiAttrName(result.name), hi);
  Attribute value;
  if (parser.parseKeyword("value") || parser.parseLParen() ||
      parser.parseAttribute(value) || parser.parseRParen())
    return failure();
  result.addAttribute(getValueAttrName(result.name), value);
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void PadOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " axis " << getAxis() << " lo ";
  printSymExpr(printer, getLo());
  printer << " hi ";
  printSymExpr(printer, getHi());
  printer << " value (";
  printer.printAttribute(getValue());
  printer << ")";
  printer.printOptionalAttrDict(
      (*this)->getAttrs(),
      /*elidedAttrs=*/{getAxisAttrName(), getLoAttrName(), getHiAttrName(),
                       getValueAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult PadOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  int64_t axis = getAxis();
  int64_t rank = static_cast<int64_t>(inputType.getShape().size());

  if (axis < 0 || axis >= rank)
    return emitOpError() << "axis (" << axis << ") is out of range for "
                         << "operand rank " << rank;
  if (!isSymExpr(getLo()) || !isSymExpr(getHi()))
    return emitOpError() << "lo and hi must be sym expressions";
  Attribute zero = sym::ConstantExprAttr::get(getContext(), 0);
  if (proveLessEqual(zero, getLo()) == Proof::Disproven)
    return emitOpError() << "lo is provably negative: " << getLo();
  if (proveLessEqual(zero, getHi()) == Proof::Disproven)
    return emitOpError() << "hi is provably negative: " << getHi();
  TypedAttr value = getValue();
  if (value.getType() != inputType.getElementType())
    return emitOpError() << "pad value type (" << value.getType()
                         << ") must match the element type ("
                         << inputType.getElementType() << ")";
  if (resultType.getShape().size() != inputType.getShape().size())
    return emitOpError() << "result rank must match operand rank";
  for (int64_t k = 0; k < rank; ++k) {
    Attribute expected = k == axis ? paddedDim(inputType.getShape()[k], getLo(),
                                               getHi(), getContext())
                                   : inputType.getShape()[k];
    if (!sym::UnificationSolver::areLogicallyEqual(resultType.getShape()[k],
                                                   expected)) {
      if (k == axis)
        return emitOpError() << "result dimension " << k
                             << " must equal operand dimension + lo + hi";
      return emitOpError() << "result dimension " << k
                           << " must equal operand dimension " << k;
    }
  }
  if (resultType.getElementType() != inputType.getElementType())
    return emitOpError() << "result element type must match operand element "
                            "type";
  return success();
}

//===----------------------------------------------------------------------===//
// PlanResultOp
//===----------------------------------------------------------------------===//

ParseResult PlanResultOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  PlanAttr plan;
  if (parser.parseOperand(input) || parser.parseKeyword("plan") ||
      parser.parseLParen() || parser.parseAttribute(plan) ||
      parser.parseRParen())
    return failure();
  result.addAttribute(getPlanAttrName(result.name), plan);
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void PlanResultOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " plan(";
  printer.printAttribute(getPlan());
  printer << ")";
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{getPlanAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult PlanResultOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  PlanAttr plan = getPlan();
  ArrayRef<Attribute> srcExtents = plan.getSrc().getExtents();
  ArrayRef<Attribute> dstExtents = plan.getDst().getExtents();

  if (inputType.getShape().size() != srcExtents.size())
    return emitOpError() << "input rank (" << inputType.getShape().size()
                         << ") must match the plan src rank ("
                         << srcExtents.size() << ")";
  if (inputType.getElementType() != plan.getSrc().getElementType())
    return emitOpError() << "input element type (" << inputType.getElementType()
                         << ") must match the plan src element type ("
                         << plan.getSrc().getElementType() << ")";
  if (resultType.getElementType() != plan.getDst().getElementType())
    return emitOpError() << "result element type ("
                         << resultType.getElementType()
                         << ") must match the plan dst element type ("
                         << plan.getDst().getElementType() << ")";

  // Disproven-only extent checks (mirrors the plan verifier's philosophy:
  // reject only provable mismatches; symbolic Unknowns pass).
  for (size_t k = 0; k < srcExtents.size(); ++k)
    if (proveEqual(inputType.getShape()[k], srcExtents[k]) == Proof::Disproven)
      return emitOpError() << "input dimension " << k
                           << " provably disagrees with the plan src extent";

  if (resultType.getShape().size() != dstExtents.size()) {
    // Canonicalized plans collapse dst axes (#B5): accept a rank change
    // when the element counts do not provably disagree.
    if (proveEqual(shapeProduct(resultType.getShape(), getContext()),
                   shapeProduct(dstExtents, getContext())) == Proof::Disproven)
      return emitOpError()
             << "result element count provably disagrees with the plan dst";
  } else {
    for (size_t k = 0; k < dstExtents.size(); ++k)
      if (proveEqual(resultType.getShape()[k], dstExtents[k]) ==
          Proof::Disproven)
        return emitOpError() << "result dimension " << k
                             << " provably disagrees with the plan dst extent";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Typed value transforms (C1, issue #141)
//===----------------------------------------------------------------------===//
//
// reloc.cast / reloc.quantize / reloc.dequantize preserve the logical shape
// and change only the element type. The numerical meaning of each policy is
// docs/reloc-typed-semantics.md; the verifiers below enforce static legality
// only, through the helpers in RelocUtils shared with the typed-plan stage
// attribute (C2). Value guards on runtime parameters and undecidable symbolic
// channel lengths are bind-time obligations (C3): a Proof::Unknown never
// rejects.

/// Parse `policy <keyword>` into `attrName`.
static ParseResult parsePolicy(OpAsmParser &parser, OperationState &result,
                               StringAttr attrName) {
  if (parser.parseKeyword("policy"))
    return failure();
  llvm::SMLoc loc = parser.getCurrentLocation();
  StringRef keyword;
  if (parser.parseKeyword(&keyword))
    return failure();
  std::optional<NumericPolicy> policy = symbolizeNumericPolicy(keyword);
  if (!policy)
    return parser.emitError(loc)
           << "unknown numerical policy '" << keyword << "'";
  result.addAttribute(attrName,
                      NumericPolicyAttr::get(parser.getContext(), *policy));
  return success();
}

/// Parse `( <attribute> )`.
static ParseResult parseParenAttr(OpAsmParser &parser, Attribute &attr) {
  return failure(parser.parseLParen() || parser.parseAttribute(attr) ||
                 parser.parseRParen());
}

/// Value transforms keep the logical shape: same rank, logically equal dims.
static LogicalResult verifyPreservedShape(Operation *op,
                                          sym::SymbolicTensorType input,
                                          sym::SymbolicTensorType result) {
  size_t rank = input.getShape().size();
  if (result.getShape().size() != rank)
    return op->emitOpError() << "result rank (" << result.getShape().size()
                             << ") must match operand rank (" << rank << ")";
  for (size_t k = 0; k < rank; ++k)
    if (!sym::UnificationSolver::areLogicallyEqual(result.getShape()[k],
                                                   input.getShape()[k]))
      return op->emitOpError()
             << "result dimension " << k << " must equal operand dimension "
             << k << " (value transforms preserve the logical shape)";
  return success();
}

template <typename OpType>
static ParseResult parseQuantLike(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  if (parser.parseOperand(input))
    return failure();
  if (succeeded(parser.parseOptionalKeyword("axis"))) {
    int64_t axis;
    if (parser.parseInteger(axis))
      return failure();
    result.addAttribute(OpType::getAxisAttrName(result.name),
                        parser.getBuilder().getI64IntegerAttr(axis));
  }
  Attribute scale;
  if (parser.parseKeyword("scale") || parseParenAttr(parser, scale))
    return failure();
  result.addAttribute(OpType::getScaleAttrName(result.name), scale);
  if (succeeded(parser.parseOptionalKeyword("zero_point"))) {
    Attribute zeroPoint;
    if (parseParenAttr(parser, zeroPoint))
      return failure();
    result.addAttribute(OpType::getZeroPointAttrName(result.name), zeroPoint);
  }
  if (parsePolicy(parser, result, OpType::getPolicyAttrName(result.name)) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

template <typename OpType>
static void printQuantLike(OpType op, OpAsmPrinter &printer) {
  printer << " " << op.getInput();
  if (std::optional<int64_t> axis = op.getAxis())
    printer << " axis " << *axis;
  printer << " scale(";
  printer.printAttribute(op.getScale());
  printer << ")";
  if (Attribute zeroPoint = op.getZeroPointAttr()) {
    printer << " zero_point(";
    printer.printAttribute(zeroPoint);
    printer << ")";
  }
  printer << " policy " << stringifyNumericPolicy(op.getPolicy());
  printer.printOptionalAttrDict(
      op->getAttrs(),
      /*elidedAttrs=*/{op.getScaleAttrName(), op.getZeroPointAttrName(),
                       op.getAxisAttrName(), op.getPolicyAttrName()});
  printOpTypes(printer, op.getInput().getType(), op.getResult().getType());
}

/// Shared quantize/dequantize verifier: signature, shape, parameters.
template <typename OpType>
static LogicalResult verifyQuantLike(OpType op, ValueTransform transform) {
  auto inputType = cast<sym::SymbolicTensorType>(op.getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(op.getResult().getType());
  auto emitError = [&]() { return op.emitOpError(); };
  if (failed(verifyValueTransformSignature(emitError, transform, op.getPolicy(),
                                           inputType.getElementType(),
                                           resultType.getElementType())))
    return failure();
  if (failed(verifyPreservedShape(op, inputType, resultType)))
    return failure();
  return verifyQuantizationParameters(emitError, inputType.getShape(),
                                      op.getScale(), op.getZeroPointAttr(),
                                      op.getAxis(), op.getPolicy());
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

void CastOp::build(OpBuilder &builder, OperationState &state, Value input,
                   Type elementType, NumericPolicy policy) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  build(builder, state,
        sym::SymbolicTensorType::get(builder.getContext(), inputType.getShape(),
                                     elementType),
        input, NumericPolicyAttr::get(builder.getContext(), policy));
}

ParseResult CastOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  if (parser.parseOperand(input) ||
      parsePolicy(parser, result, getPolicyAttrName(result.name)) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void CastOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " policy "
          << stringifyNumericPolicy(getPolicy());
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{getPolicyAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult CastOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  if (failed(verifyValueTransformSignature(
          [&]() { return emitOpError(); }, ValueTransform::Cast, getPolicy(),
          inputType.getElementType(), resultType.getElementType())))
    return failure();
  return verifyPreservedShape(*this, inputType, resultType);
}

//===----------------------------------------------------------------------===//
// QuantizeOp
//===----------------------------------------------------------------------===//

void QuantizeOp::build(OpBuilder &builder, OperationState &state, Value input,
                       Attribute scale, Attribute zeroPoint,
                       std::optional<int64_t> axis, NumericPolicy policy) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  auto resultType = sym::SymbolicTensorType::get(
      builder.getContext(), inputType.getShape(), builder.getIntegerType(8));
  build(builder, state, resultType, input, scale, zeroPoint,
        axis ? builder.getI64IntegerAttr(*axis) : IntegerAttr(),
        NumericPolicyAttr::get(builder.getContext(), policy));
}

ParseResult QuantizeOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseQuantLike<QuantizeOp>(parser, result);
}

void QuantizeOp::print(OpAsmPrinter &printer) {
  printQuantLike(*this, printer);
}

LogicalResult QuantizeOp::verify() {
  return verifyQuantLike(*this, ValueTransform::Quantize);
}

//===----------------------------------------------------------------------===//
// DequantizeOp
//===----------------------------------------------------------------------===//

void DequantizeOp::build(OpBuilder &builder, OperationState &state, Value input,
                         Attribute scale, Attribute zeroPoint,
                         std::optional<int64_t> axis, NumericPolicy policy) {
  auto inputType = cast<sym::SymbolicTensorType>(input.getType());
  auto resultType = sym::SymbolicTensorType::get(
      builder.getContext(), inputType.getShape(), builder.getF32Type());
  build(builder, state, resultType, input, scale, zeroPoint,
        axis ? builder.getI64IntegerAttr(*axis) : IntegerAttr(),
        NumericPolicyAttr::get(builder.getContext(), policy));
}

ParseResult DequantizeOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseQuantLike<DequantizeOp>(parser, result);
}

void DequantizeOp::print(OpAsmPrinter &printer) {
  printQuantLike(*this, printer);
}

LogicalResult DequantizeOp::verify() {
  return verifyQuantLike(*this, ValueTransform::Dequantize);
}

//===----------------------------------------------------------------------===//
// TypedPlanResultOp (C2, issue #142)
//===----------------------------------------------------------------------===//

ParseResult TypedPlanResultOp::parse(OpAsmParser &parser,
                                     OperationState &result) {
  OpAsmParser::UnresolvedOperand input;
  TypedPlanAttr plan;
  if (parser.parseOperand(input) || parser.parseKeyword("plan") ||
      parser.parseLParen() || parser.parseAttribute(plan) ||
      parser.parseRParen())
    return failure();
  result.addAttribute(getPlanAttrName(result.name), plan);
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  Type inputType, resultType;
  if (parseOpTypes(parser, inputType, resultType) ||
      parser.resolveOperand(input, inputType, result.operands))
    return failure();
  result.addTypes(resultType);
  return success();
}

void TypedPlanResultOp::print(OpAsmPrinter &printer) {
  printer << " " << getInput() << " plan(";
  printer.printAttribute(getPlan());
  printer << ")";
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{getPlanAttrName()});
  printOpTypes(printer, getInput().getType(), getResult().getType());
}

LogicalResult TypedPlanResultOp::verify() {
  auto inputType = cast<sym::SymbolicTensorType>(getInput().getType());
  auto resultType = cast<sym::SymbolicTensorType>(getResult().getType());
  TypedPlanAttr plan = getPlan();
  ArrayRef<Attribute> sourceExtents = plan.getSource().getExtents();
  ArrayRef<Attribute> resultExtents = plan.getResult().getExtents();

  if (inputType.getShape().size() != sourceExtents.size())
    return emitOpError() << "input rank (" << inputType.getShape().size()
                         << ") must match the typed plan source rank ("
                         << sourceExtents.size() << ")";
  if (inputType.getElementType() != plan.getSource().getElementType())
    return emitOpError() << "input element type (" << inputType.getElementType()
                         << ") must match the typed plan source element type ("
                         << plan.getSource().getElementType() << ")";
  if (resultType.getElementType() != plan.getResult().getElementType())
    return emitOpError() << "result element type ("
                         << resultType.getElementType()
                         << ") must match the typed plan result element type ("
                         << plan.getResult().getElementType() << ")";
  // The typed plan's result descriptor keeps the logical rank (channel maps
  // are written over it), so ranks match exactly; extents are checked as
  // disproven-only, like plan_result.
  if (resultType.getShape().size() != resultExtents.size())
    return emitOpError() << "result rank (" << resultType.getShape().size()
                         << ") must match the typed plan result rank ("
                         << resultExtents.size() << ")";
  for (size_t k = 0; k < sourceExtents.size(); ++k)
    if (proveEqual(inputType.getShape()[k], sourceExtents[k]) ==
        Proof::Disproven)
      return emitOpError() << "input dimension " << k
                           << " provably disagrees with the typed plan source "
                              "extent";
  for (size_t k = 0; k < resultExtents.size(); ++k)
    if (proveEqual(resultType.getShape()[k], resultExtents[k]) ==
        Proof::Disproven)
      return emitOpError() << "result dimension " << k
                           << " provably disagrees with the typed plan result "
                              "extent";
  return success();
}

//===----------------------------------------------------------------------===//
// TableGen'd Operation Definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "RelocOps.cpp.inc"
