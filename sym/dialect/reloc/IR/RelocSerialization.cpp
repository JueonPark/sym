//===- RelocSerialization.cpp - Plan wire-format encoder ------------------===//
//
// Implements wire format v0 (docs/reloc-plan-format.md). The body is
// buffered while the symbol table is built by first use, then the header,
// table, and body are concatenated — table/body drift is impossible.
//
//===----------------------------------------------------------------------===//

#include "RelocSerialization.h"
#include "SymDialect.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"

using namespace mlir;
using namespace mlir::reloc;

namespace {

// Expression opcodes (docs/reloc-plan-format.md, "Expressions").
enum : uint8_t {
  kPushSym = 0x00,
  kPushConst = 0x01,
  kAdd = 0x02,
  kSub = 0x03,
  kMul = 0x04,
  kFloorDiv = 0x05,
  kMod = 0x06,
  kPushDim = 0x07,
};

// Element type kinds (docs/reloc-plan-format.md, "Element types").
enum : uint8_t {
  kFloat = 0,
  kBFloat = 1,
  kInt = 2,
  kIndex = 3,
};

// v1 stage bytes (docs/reloc-plan-format.md, "Wire Format v1").
enum : uint8_t { kSignless = 0, kSigned = 1 };
enum : uint8_t { kParamNone = 0, kParamInline = 1, kParamBinding = 2 };

class PlanEncoder {
public:
  explicit PlanEncoder(Location loc) : loc(loc) {}
  FailureOr<std::vector<uint8_t>>
  encodeWindows(uint32_t inputs, ArrayRef<WindowPlanResultOp> results) {
    emitU32(inputs);
    emitU32(results.size());
    for (auto op : results) {
      auto arg = dyn_cast<BlockArgument>(op.getInput());
      auto shape =
          cast<sym::SymbolicTensorType>(op.getResult().getType()).getShape();
      if (!arg || arg.getArgNumber() >= inputs)
        return failure();
      emitU32(arg.getArgNumber());
      emitI64(op.getBase());
      emitU32(shape.size());
      for (Attribute dim : shape) {
        auto c = dyn_cast<sym::ConstantExprAttr>(dim);
        if (!c)
          return failure();
        emitI64(c.getValue());
      }
      auto typed = dyn_cast<TypedPlanAttr>(op.getPlan());
      auto blob =
          typed ? encodeTypedPlan(typed, op.getLoc())
                : encodePlan(dyn_cast<PlanAttr>(op.getPlan()), op.getLoc());
      if (failed(blob) || blob->size() > UINT32_MAX)
        return failure();
      emitU32(blob->size());
      body.insert(body.end(), blob->begin(), blob->end());
    }
    return assemble(3, nullptr);
  }

  std::vector<uint8_t> encodeAsyncH2D(AsyncH2DPlanOp plan) {
    auto src = cast<sym::SymbolicTensorType>(plan.getInput().getType());
    // The verifier restricts the element type to representable payloads.
    if (failed(emitType(src.getElementType())))
      return {};
    emitU32(src.getShape().size());
    emitI64(plan.getBytes());
    for (Attribute dim : src.getShape())
      emitI64(cast<sym::ConstantExprAttr>(dim).getValue());
    return assemble(6, nullptr);
  }

  std::vector<uint8_t> encodeD2H(D2HPlanOp plan) {
    auto shape =
        cast<sym::SymbolicTensorType>(plan.getInput().getType()).getShape();
    emitU32(plan.getFactor());
    emitU32(plan.getOriginal());
    emitU32(shape.size());
    for (int64_t cut : plan.getCuts())
      emitU32(cut);
    for (Attribute dim : shape)
      emitI64(cast<sym::ConstantExprAttr>(dim).getValue());
    return assemble(5, nullptr);
  }

  std::vector<uint8_t> encodeMask(MaskedFillPlanOp plan) {
    auto src = cast<sym::SymbolicTensorType>(plan.getInput().getType());
    auto mask = cast<sym::SymbolicTensorType>(plan.getMask().getType());
    emitU32(src.getElementType().getIntOrFloatBitWidth());
    emitU32(plan.getBits());
    emitU32(src.getShape().size());
    emitU32(mask.getShape().size());
    for (auto tensor : {src, mask})
      for (auto extent : tensor.getShape())
        emitI64(cast<sym::ConstantExprAttr>(extent).getValue());
    for (auto stride : plan.getReads())
      emitI64(stride);
    return assemble(4, nullptr);
  }

  FailureOr<std::vector<uint8_t>> encode(PlanAttr plan,
                                         std::vector<std::string> *symbolNames);
  FailureOr<std::vector<uint8_t>>
  encodeTyped(TypedPlanAttr plan, std::vector<std::string> *symbolNames);
  FailureOr<std::vector<uint8_t>>
  encodeIndexed(IndexedPlanAttr plan, std::vector<std::string> *symbolNames) {
    if (failed(emitDesc(plan.getSource())) ||
        failed(emitDesc(plan.getIndices())) ||
        failed(emitDesc(plan.getResult())))
      return failure();
    // Older v2 readers reject flagged modes as unsupported axes.
    if (plan.getEmbeddingAxis())
      emitU32(1u << 30); // Whole table rows with the original ID shape.
    else if (auto axis = plan.getTakeAlongAxis())
      emitU32((1u << 31) | static_cast<uint32_t>(axis.getInt()));
    else
      emitU32(plan.getGatherAxis() ? plan.getGatherAxis().getInt() : 0);
    emitU8(plan.getPolicy() == "ieee_rne" ? 0 : 1);
    return assemble(2, symbolNames);
  }

private:
  // --- primitive emitters (into `body`) ---
  void emitU8(uint8_t value) { body.push_back(value); }
  void emitU32(uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8)
      body.push_back(static_cast<uint8_t>(value >> shift));
  }
  void emitU64(uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8)
      body.push_back(static_cast<uint8_t>(value >> shift));
  }
  void emitI64(int64_t value) { emitU64(static_cast<uint64_t>(value)); }
  void emitStr(StringRef str) {
    emitU32(str.size());
    body.insert(body.end(), str.begin(), str.end());
  }

  // --- symbol table (first use in encoding order) ---
  uint32_t symbolIndex(StringRef name) {
    for (auto [index, existing] : llvm::enumerate(symbols))
      if (existing == name)
        return index;
    symbols.push_back(name);
    return symbols.size() - 1;
  }

  // --- composite emitters ---
  LogicalResult emitExpr(Attribute expr);
  LogicalResult emitExprOps(Attribute expr, uint32_t &opCount,
                            std::vector<uint8_t> &ops);
  LogicalResult emitAffineExprOps(AffineExpr expr, uint32_t &opCount,
                                  std::vector<uint8_t> &ops,
                                  ArrayAttr channelSymbols = nullptr);
  LogicalResult emitInverseResult(AffineExpr expr);
  LogicalResult emitType(Type type);
  LogicalResult emitDesc(TensorDescAttr desc);
  LogicalResult emitTypedValue(TypedAttr value);
  // v0 sections 3..12 into `body` (shared by v0 and the v1 layout section).
  LogicalResult emitLayoutBody(PlanAttr plan);
  // v1 stage pieces.
  LogicalResult emitStageType(Type type, bool isSigned);
  LogicalResult emitParam(Attribute param);
  LogicalResult emitStage(ValueStageAttr stage, ArrayAttr channelSymbols);
  // header + symbol table + body.
  std::vector<uint8_t> assemble(uint32_t version,
                                std::vector<std::string> *symbolNames);

  Location loc;
  std::vector<uint8_t> body;
  SmallVector<StringRef> symbols;
};

/// Append postfix ops for a sym expression into `ops`, counting them.
LogicalResult PlanEncoder::emitExprOps(Attribute expr, uint32_t &opCount,
                                       std::vector<uint8_t> &ops) {
  auto pushByte = [&](uint8_t b) { ops.push_back(b); };
  auto pushU32 = [&](uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8)
      ops.push_back(static_cast<uint8_t>(v >> shift));
  };
  auto pushI64 = [&](int64_t v) {
    auto bits = static_cast<uint64_t>(v);
    for (int shift = 0; shift < 64; shift += 8)
      ops.push_back(static_cast<uint8_t>(bits >> shift));
  };

  if (auto constant = dyn_cast<sym::ConstantExprAttr>(expr)) {
    pushByte(kPushConst);
    pushI64(constant.getValue());
    ++opCount;
    return success();
  }
  if (auto symbol = dyn_cast<sym::SymbolExprAttr>(expr)) {
    pushByte(kPushSym);
    pushU32(symbolIndex(symbol.getName()));
    ++opCount;
    return success();
  }
  if (auto binary = dyn_cast<sym::BinaryExprAttr>(expr)) {
    if (failed(emitExprOps(binary.getLhs(), opCount, ops)) ||
        failed(emitExprOps(binary.getRhs(), opCount, ops)))
      return failure();
    uint8_t opcode;
    switch (binary.getOpcode()) {
    case sym::SymbolicExprOp::Add:
      opcode = kAdd;
      break;
    case sym::SymbolicExprOp::Sub:
      opcode = kSub;
      break;
    case sym::SymbolicExprOp::Mul:
      opcode = kMul;
      break;
    case sym::SymbolicExprOp::Div:
      opcode = kFloorDiv;
      break;
    case sym::SymbolicExprOp::Mod:
      opcode = kMod;
      break;
    }
    pushByte(opcode);
    ++opCount;
    return success();
  }
  return emitError(loc) << "cannot encode non-sym expression: " << expr;
}

LogicalResult PlanEncoder::emitExpr(Attribute expr) {
  uint32_t opCount = 0;
  std::vector<uint8_t> ops;
  if (failed(emitExprOps(expr, opCount, ops)))
    return failure();
  emitU32(opCount);
  body.insert(body.end(), ops.begin(), ops.end());
  return success();
}

/// Append postfix ops for an affine expression: the inverse map (dims only)
/// or, with `channelSymbols`, a v1 channel map whose symbol positions name
/// entries of that list (encoded through the wire symbol table).
LogicalResult PlanEncoder::emitAffineExprOps(AffineExpr expr, uint32_t &opCount,
                                             std::vector<uint8_t> &ops,
                                             ArrayAttr channelSymbols) {
  auto pushByte = [&](uint8_t b) { ops.push_back(b); };
  auto pushU32 = [&](uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8)
      ops.push_back(static_cast<uint8_t>(v >> shift));
  };
  auto pushI64 = [&](int64_t v) {
    auto bits = static_cast<uint64_t>(v);
    for (int shift = 0; shift < 64; shift += 8)
      ops.push_back(static_cast<uint8_t>(bits >> shift));
  };

  if (auto constant = dyn_cast<AffineConstantExpr>(expr)) {
    pushByte(kPushConst);
    pushI64(constant.getValue());
    ++opCount;
    return success();
  }
  if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
    pushByte(kPushDim);
    pushU32(dim.getPosition());
    ++opCount;
    return success();
  }
  if (auto symbol = dyn_cast<AffineSymbolExpr>(expr)) {
    if (!channelSymbols || symbol.getPosition() >= channelSymbols.size())
      return emitError(loc) << "inverse map uses an expression not "
                               "representable in wire format v0 (affine "
                               "symbols)";
    auto name = dyn_cast<StringAttr>(channelSymbols[symbol.getPosition()]);
    if (!name)
      return emitError(loc) << "channel map symbol is not a string";
    pushByte(kPushSym);
    pushU32(symbolIndex(name.getValue()));
    ++opCount;
    return success();
  }
  if (auto binary = dyn_cast<AffineBinaryOpExpr>(expr)) {
    uint8_t opcode;
    switch (binary.getKind()) {
    case AffineExprKind::Add:
      opcode = kAdd;
      break;
    case AffineExprKind::Mul:
      opcode = kMul;
      break;
    case AffineExprKind::FloorDiv:
      opcode = kFloorDiv;
      break;
    case AffineExprKind::Mod:
      opcode = kMod;
      break;
    default:
      return emitError(loc)
             << "affine map uses an operation not representable in the wire "
                "format (ceildiv)";
    }
    if (failed(
            emitAffineExprOps(binary.getLHS(), opCount, ops, channelSymbols)) ||
        failed(
            emitAffineExprOps(binary.getRHS(), opCount, ops, channelSymbols)))
      return failure();
    pushByte(opcode);
    ++opCount;
    return success();
  }
  return emitError(loc) << "inverse map uses an expression not representable "
                           "in wire format v0 (affine symbols)";
}

LogicalResult PlanEncoder::emitInverseResult(AffineExpr expr) {
  uint32_t opCount = 0;
  std::vector<uint8_t> ops;
  if (failed(emitAffineExprOps(expr, opCount, ops)))
    return failure();
  emitU32(opCount);
  body.insert(body.end(), ops.begin(), ops.end());
  return success();
}

LogicalResult PlanEncoder::emitType(Type type) {
  if (auto floatType = dyn_cast<FloatType>(type)) {
    if (type.isBF16()) {
      emitU8(kBFloat);
      emitU32(16);
      return success();
    }
    if (type.isF16() || type.isF32() || type.isF64()) {
      emitU8(kFloat);
      emitU32(floatType.getWidth());
      return success();
    }
    return emitError(loc) << "element type not representable in wire format "
                             "v0: "
                          << type;
  }
  if (auto intType = dyn_cast<IntegerType>(type)) {
    if (!intType.isSignless())
      return emitError(loc) << "signed/unsigned integer element types are "
                               "not representable in wire format v0 "
                               "(signless only): "
                            << type;
    if (intType.getWidth() > 64)
      return emitError(loc) << "integer element type wider than 64 bits not "
                               "representable in wire format v0: "
                            << type;
    emitU8(kInt);
    emitU32(intType.getWidth());
    return success();
  }
  if (isa<IndexType>(type)) {
    emitU8(kIndex);
    emitU32(64);
    return success();
  }
  return emitError(loc) << "element type not representable in wire format "
                           "v0: "
                        << type;
}

LogicalResult PlanEncoder::emitDesc(TensorDescAttr desc) {
  emitU32(desc.getExtents().size());
  for (Attribute extent : desc.getExtents())
    if (failed(emitExpr(extent)))
      return failure();
  emitU32(desc.getStrides().size());
  for (Attribute stride : desc.getStrides())
    if (failed(emitExpr(stride)))
      return failure();
  if (failed(emitExpr(desc.getOffset())))
    return failure();
  return emitType(desc.getElementType());
}

LogicalResult PlanEncoder::emitTypedValue(TypedAttr value) {
  if (failed(emitType(value.getType())))
    return failure();
  uint64_t raw;
  if (auto floatValue = dyn_cast<FloatAttr>(value)) {
    raw = floatValue.getValue().bitcastToAPInt().getZExtValue();
  } else if (auto intValue = dyn_cast<IntegerAttr>(value)) {
    if (intValue.getValue().getBitWidth() > 64)
      return emitError(loc) << "pad value wider than 64 bits not "
                               "representable in wire format v0";
    raw = intValue.getValue().getZExtValue();
  } else {
    return emitError(loc) << "pad value not representable in wire format "
                             "v0: "
                          << value;
  }
  // u64 raw bits, little-endian.
  for (int shift = 0; shift < 64; shift += 8)
    body.push_back(static_cast<uint8_t>(raw >> shift));
  return success();
}

FailureOr<std::vector<uint8_t>>
PlanEncoder::encode(PlanAttr plan, std::vector<std::string> *symbolNames) {
  if (failed(emitLayoutBody(plan)))
    return failure();
  return assemble(/*version=*/0, symbolNames);
}

LogicalResult PlanEncoder::emitLayoutBody(PlanAttr plan) {
  // Sections 3..12 into `body`; the symbol table fills up as a side effect.
  if (failed(emitDesc(plan.getSrc())) || failed(emitDesc(plan.getDst())))
    return failure();

  ArrayRef<int64_t> perm = plan.getPerm().asArrayRef();
  emitU32(perm.size());
  for (int64_t value : perm)
    emitU32(static_cast<uint32_t>(value));

  emitU32(plan.getAxes().size());
  for (AxisInfoAttr axis : plan.getAxes()) {
    emitStr(axis.getName());
    if (failed(emitExpr(axis.getExtent())) ||
        failed(emitExpr(axis.getSrcStride())) ||
        failed(emitExpr(axis.getDstStride())))
      return failure();
  }

  emitU32(plan.getPadFill().size());
  for (PadFillAttr pad : plan.getPadFill()) {
    emitU32(static_cast<uint32_t>(pad.getDstAxis()));
    if (failed(emitExpr(pad.getLo())) || failed(emitExpr(pad.getHi())) ||
        failed(emitTypedValue(pad.getValue())))
      return failure();
  }

  emitU32(plan.getDivisibility().size());
  for (DivisibilityAttr divisibility : plan.getDivisibility()) {
    if (failed(emitExpr(divisibility.getExpr())))
      return failure();
    emitI64(divisibility.getDivisor());
  }

  emitU32(plan.getAlignment().size());
  for (AlignmentAttr alignment : plan.getAlignment()) {
    emitU32(static_cast<uint32_t>(alignment.getAxis()));
    emitI64(alignment.getBytes());
  }

  ArrayRef<bool> contiguity = plan.getContiguity().asArrayRef();
  emitU32(contiguity.size());
  for (bool flag : contiguity)
    emitU8(flag ? 1 : 0);

  emitU8(plan.getNoCopy() ? 1 : 0);
  emitU8(plan.getRuntimePadCheck() ? 1 : 0);

  AffineMap inverse = plan.getInverse().getValue();
  emitU32(inverse.getNumDims());
  emitU32(inverse.getNumResults());
  for (AffineExpr result : inverse.getResults())
    if (failed(emitInverseResult(result)))
      return failure();
  return success();
}

LogicalResult PlanEncoder::emitStageType(Type type, bool isSigned) {
  if (failed(emitType(type)))
    return failure();
  emitU8(isSigned ? kSigned : kSignless);
  return success();
}

LogicalResult PlanEncoder::emitParam(Attribute param) {
  if (!param) {
    emitU8(kParamNone);
    return success();
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(param)) {
    ShapedType type = dense.getType();
    if (type.getRank() > 1)
      return emitError(loc) << "inline parameter rank above 1 is not "
                               "representable in wire format v1";
    emitU8(kParamInline);
    emitU8(static_cast<uint8_t>(type.getRank()));
    if (failed(emitType(type.getElementType())))
      return failure();
    const int64_t count = type.getRank() == 0 ? 1 : type.getDimSize(0);
    emitU32(static_cast<uint32_t>(count));
    if (isa<FloatType>(type.getElementType())) {
      for (APFloat value : dense.getValues<APFloat>())
        emitU64(value.bitcastToAPInt().getZExtValue());
    } else {
      for (APInt value : dense.getValues<APInt>()) {
        if (value.getBitWidth() > 64)
          return emitError(loc) << "inline parameter wider than 64 bits is "
                                   "not representable in wire format v1";
        emitU64(value.getZExtValue());
      }
    }
    return success();
  }
  if (auto binding = dyn_cast<ParamBindingAttr>(param)) {
    emitU8(kParamBinding);
    emitStr(binding.getName());
    emitU8(static_cast<uint8_t>(binding.getExtents().size()));
    for (Attribute extent : binding.getExtents())
      if (failed(emitExpr(extent)))
        return failure();
    return emitType(binding.getElementType());
  }
  return emitError(loc) << "parameter is neither a dense constant nor a "
                           "#reloc.binding: "
                        << param;
}

LogicalResult PlanEncoder::emitStage(ValueStageAttr stage,
                                     ArrayAttr channelSymbols) {
  emitU8(static_cast<uint8_t>(stage.getTransform()));
  emitU8(static_cast<uint8_t>(stage.getPolicy()));
  // Signedness is semantic: int8 storage is signless, the quantize output
  // and dequantize input are signed by the operation.
  const bool quantize = stage.getTransform() == ValueTransform::Quantize;
  const bool dequantize = stage.getTransform() == ValueTransform::Dequantize;
  if (failed(emitStageType(stage.getInputType(), dequantize)) ||
      failed(emitStageType(stage.getOutputType(), quantize)))
    return failure();
  emitU32(stage.getShape().size());
  for (Attribute extent : stage.getShape())
    if (failed(emitExpr(extent)))
      return failure();
  if (failed(emitParam(stage.getScale())) ||
      failed(emitParam(stage.getZeroPoint())))
    return failure();
  emitI64(stage.getAxis());
  AffineMap channel = stage.getChannel();
  emitU8(channel ? 1 : 0);
  if (channel) {
    emitU32(channel.getNumDims());
    uint32_t opCount = 0;
    std::vector<uint8_t> ops;
    if (failed(emitAffineExprOps(channel.getResult(0), opCount, ops,
                                 channelSymbols)))
      return failure();
    emitU32(opCount);
    body.insert(body.end(), ops.begin(), ops.end());
  }
  return success();
}

FailureOr<std::vector<uint8_t>>
PlanEncoder::encodeTyped(TypedPlanAttr plan,
                         std::vector<std::string> *symbolNames) {
  // 3-4: logical descriptors. 5: the v0 layout body. 6: stages. 7: fills.
  if (failed(emitDesc(plan.getSource())) || failed(emitDesc(plan.getResult())))
    return failure();
  if (failed(emitLayoutBody(plan.getLayout())))
    return failure();
  emitU32(plan.getStages().size());
  for (ValueStageAttr stage : plan.getStages())
    if (failed(emitStage(stage, plan.getSymbols())))
      return failure();
  emitU32(plan.getFills().size());
  for (TypedFillAttr fill : plan.getFills()) {
    emitU32(static_cast<uint32_t>(fill.getDstAxis()));
    emitU32(static_cast<uint32_t>(fill.getStage()));
    if (failed(emitTypedValue(fill.getValue())))
      return failure();
  }
  return assemble(/*version=*/1, symbolNames);
}

std::vector<uint8_t>
PlanEncoder::assemble(uint32_t version, std::vector<std::string> *symbolNames) {
  // Assemble: header + symbol table + body.
  std::vector<uint8_t> out;
  out.reserve(body.size() + 64);
  const char magic[4] = {'R', 'P', 'L', 'N'};
  out.insert(out.end(), magic, magic + 4);
  for (int shift = 0; shift < 32; shift += 8) // version u32
    out.push_back(static_cast<uint8_t>(version >> shift));
  for (int shift = 0; shift < 32; shift += 8) // symbol count
    out.push_back(
        static_cast<uint8_t>(static_cast<uint32_t>(symbols.size()) >> shift));
  for (StringRef name : symbols) {
    for (int shift = 0; shift < 32; shift += 8)
      out.push_back(
          static_cast<uint8_t>(static_cast<uint32_t>(name.size()) >> shift));
    out.insert(out.end(), name.begin(), name.end());
  }
  out.insert(out.end(), body.begin(), body.end());
  if (symbolNames) {
    symbolNames->clear();
    for (StringRef name : symbols)
      symbolNames->push_back(name.str());
  }
  return out;
}

} // namespace

std::vector<uint8_t> mlir::reloc::encodeAsyncH2DPlan(AsyncH2DPlanOp plan) {
  return PlanEncoder(plan.getLoc()).encodeAsyncH2D(plan);
}

std::vector<uint8_t> mlir::reloc::encodeD2HPlan(D2HPlanOp plan) {
  return PlanEncoder(plan.getLoc()).encodeD2H(plan);
}

std::vector<uint8_t> mlir::reloc::encodeMaskedFillPlan(MaskedFillPlanOp plan) {
  return PlanEncoder(plan.getLoc()).encodeMask(plan);
}

FailureOr<std::vector<uint8_t>> mlir::reloc::encodeWindowPlans(
    uint32_t inputs, ArrayRef<WindowPlanResultOp> results, Location loc) {
  return PlanEncoder(loc).encodeWindows(inputs, results);
}

FailureOr<std::vector<uint8_t>>
mlir::reloc::encodeIndexedPlan(IndexedPlanAttr plan, Location loc,
                               std::vector<std::string> *symbolNames) {
  if (!plan)
    return failure();
  return PlanEncoder(loc).encodeIndexed(plan, symbolNames);
}

FailureOr<std::vector<uint8_t>>
mlir::reloc::encodePlan(PlanAttr plan, Location loc,
                        std::vector<std::string> *symbolNames) {
  if (!plan) {
    emitError(loc) << "cannot encode a null plan";
    return failure();
  }
  // Wire format v0 is layout-only: a plan whose element type changes is the
  // layout part of a #reloc.typed_plan (C2) and needs C3's typed artifact.
  if (plan.getSrc().getElementType() != plan.getDst().getElementType()) {
    emitError(loc) << "wire format v0 encodes layout-only plans: source "
                      "element type "
                   << plan.getSrc().getElementType()
                   << " differs from destination element type "
                   << plan.getDst().getElementType()
                   << " (typed plans need the C3 artifact)";
    return failure();
  }
  return PlanEncoder(loc).encode(plan, symbolNames);
}

FailureOr<std::vector<uint8_t>>
mlir::reloc::encodeTypedPlan(TypedPlanAttr plan, Location loc,
                             std::vector<std::string> *symbolNames) {
  if (!plan) {
    emitError(loc) << "cannot encode a null typed plan";
    return failure();
  }
  return PlanEncoder(loc).encodeTyped(plan, symbolNames);
}
