//===- RelocAttributes.cpp - Reloc dialect attribute implementation -------===//
//
// This file implements the Reloc dialect attributes.
//
//===----------------------------------------------------------------------===//

#include "RelocDialect.h"
#include "RelocUtils.h"
#include "SymDialect.h"
#include "SymUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::reloc;

LogicalResult
IndexedPlanAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                        TensorDescAttr source, TensorDescAttr indices,
                        TensorDescAttr result, StringRef policy,
                        IntegerAttr gatherAxis, IntegerAttr takeAlongAxis,
                        IntegerAttr embeddingAxis) {
  for (auto desc : {source, indices, result}) {
    if (desc.getExtents().empty() || !desc.getStrides().empty() ||
        !sym::UnificationSolver::isConstantValue(desc.getOffset(), 0))
      return emitError() << "indexed plan requires dense, zero-offset, "
                            "positive-rank descriptors";
    for (Attribute extent : desc.getExtents())
      if (auto c = dyn_cast<sym::ConstantExprAttr>(extent);
          c && c.getValue() <= 0)
        return emitError() << "indexed plan extents must be positive";
  }
  Type indexType = indices.getElementType();
  auto src = source.getExtents(), dst = result.getExtents();
  bool integer =
      indexType.isSignlessInteger(32) || indexType.isSignlessInteger(64);
  if (embeddingAxis) {
    auto ids = indices.getExtents();
    if (gatherAxis || takeAlongAxis ||
        !embeddingAxis.getType().isSignlessInteger(64) ||
        embeddingAxis.getInt() != 0 || !integer || src.size() != 2)
      return emitError()
             << "embedding requires a matrix table, i32/i64 IDs and axis 0";
    if (dst.size() != ids.size() + 1 || dst.drop_back() != ids ||
        dst.back() != src[1])
      return emitError() << "embedding result must have the ID shape followed "
                            "by the row width";
  } else if (takeAlongAxis) {
    auto ids = indices.getExtents();
    if (gatherAxis || !takeAlongAxis.getType().isSignlessInteger(64) ||
        takeAlongAxis.getInt() < 0 || takeAlongAxis.getInt() > 1 ||
        !indexType.isSignlessInteger(64) || src.size() != 2 ||
        ids.size() != 2 || dst.size() != 2)
      return emitError()
             << "take_along_dim requires matrices, i64 indices and axis 0 or 1";
    size_t axis = takeAlongAxis.getInt(), other = 1 - axis;
    auto extent = ids[other];
    if (sym::UnificationSolver::isConstantValue(extent, 1))
      extent = src[other];
    else if (extent != src[other] &&
             !sym::UnificationSolver::isConstantValue(src[other], 1))
      return emitError() << "cannot prove take_along_dim broadcast";
    if (dst[axis] != ids[axis] || dst[other] != extent)
      return emitError()
             << "take_along_dim result must have the broadcast shape";
  } else if (gatherAxis) {
    if (!gatherAxis.getType().isSignlessInteger(64) ||
        gatherAxis.getInt() < 0 || gatherAxis.getInt() > 1 || !integer ||
        src.size() != 2 || indices.getExtents().size() != 2)
      return emitError()
             << "gather requires matrices, i32/i64 indices and axis 0 or 1";
    if (dst != indices.getExtents())
      return emitError() << "gather result must have the index shape";
    size_t other = 1 - gatherAxis.getInt();
    auto available = dyn_cast<sym::ConstantExprAttr>(src[other]);
    auto requested = dyn_cast<sym::ConstantExprAttr>(dst[other]);
    if (available && requested && requested.getValue() > available.getValue())
      return emitError() << "gather exceeds the non-selected source dimension";
  } else {
    if (indices.getExtents().size() != 1 || !integer)
      return emitError() << "indices must be a rank-one i32/i64 tensor";
    if (src.size() != dst.size())
      return emitError() << "index_select preserves source rank";
    for (size_t i = 0; i < dst.size(); ++i)
      if (proveEqual(dst[i], i == 0 ? indices.getExtents()[0] : src[i]) ==
          Proof::Disproven)
        return emitError() << "index_select result extent mismatch at axis "
                           << i;
  }
  Type from = source.getElementType(), to = result.getElementType();
  bool identity =
      from == to && (from.isF32() || from.isF16() || from.isSignlessInteger(8));
  if ((identity && policy == "exact") ||
      (from.isF32() && to.isF16() && policy == "ieee_rne") ||
      (from.isF16() && to.isF32() && policy == "exact"))
    return success();
  return emitError() << "indexed plan supports identity or f32/f16 casts with "
                        "the matching policy";
}

//===----------------------------------------------------------------------===//
// Shared parse helpers
//===----------------------------------------------------------------------===//

/// Parse `[expr, expr, ...]` (possibly empty) into `out`.
static ParseResult parseExprList(AsmParser &parser,
                                 SmallVectorImpl<Attribute> &out) {
  return parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                        [&]() -> ParseResult {
                                          Attribute expr = parseSymExpr(parser);
                                          if (!expr)
                                            return failure();
                                          out.push_back(expr);
                                          return success();
                                        });
}

/// Print `[expr, expr, ...]`.
static void printExprList(AsmPrinter &printer, ArrayRef<Attribute> exprs) {
  printer << "[";
  llvm::interleaveComma(exprs, printer,
                        [&](Attribute expr) { printSymExpr(printer, expr); });
  printer << "]";
}

//===----------------------------------------------------------------------===//
// TensorDescAttr
//===----------------------------------------------------------------------===//

/// Parse a tensor descriptor body:
///   [extents], elemType (, strides = [exprs])? (, offset = expr)?
/// Shared with PlanAttr's parser (which prefixes it with `tensor<`).
static TensorDescAttr parseTensorDescBody(AsmParser &parser) {
  MLIRContext *ctx = parser.getContext();

  SmallVector<Attribute> extents;
  if (parseExprList(parser, extents) || parser.parseComma())
    return {};

  Type elementType;
  if (parser.parseType(elementType))
    return {};

  SmallVector<Attribute> strides;
  Attribute offset = sym::ConstantExprAttr::get(ctx, 0);
  if (succeeded(parser.parseOptionalComma())) {
    bool parsedStrides = false;
    if (succeeded(parser.parseOptionalKeyword("strides"))) {
      if (parser.parseEqual() || parseExprList(parser, strides))
        return {};
      parsedStrides = true;
    }
    bool expectOffset =
        !parsedStrides || succeeded(parser.parseOptionalComma());
    if (expectOffset) {
      if (parser.parseKeyword("offset") || parser.parseEqual())
        return {};
      offset = parseSymExpr(parser);
      if (!offset)
        return {};
    }
  }

  return TensorDescAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      extents, strides, offset, elementType);
}

/// Print a tensor descriptor body, omitting default strides/offset.
static void printTensorDescBody(AsmPrinter &printer, TensorDescAttr desc) {
  printExprList(printer, desc.getExtents());
  printer << ", " << desc.getElementType();
  if (!desc.getStrides().empty()) {
    printer << ", strides = ";
    printExprList(printer, desc.getStrides());
  }
  if (!sym::UnificationSolver::isConstantValue(desc.getOffset(), 0)) {
    printer << ", offset = ";
    printSymExpr(printer, desc.getOffset());
  }
}

Attribute TensorDescAttr::parse(AsmParser &parser, Type type) {
  if (parser.parseLess())
    return {};
  TensorDescAttr desc = parseTensorDescBody(parser);
  if (!desc || parser.parseGreater())
    return {};
  return desc;
}

void TensorDescAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printTensorDescBody(printer, *this);
  printer << ">";
}

LogicalResult
TensorDescAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       ArrayRef<Attribute> extents, ArrayRef<Attribute> strides,
                       Attribute offset, Type elementType) {
  for (Attribute extent : extents)
    if (!isSymExpr(extent))
      return emitError() << "extent must be a sym expression (symbol, "
                            "constant, or binary), but got: "
                         << extent;
  for (Attribute stride : strides)
    if (!isSymExpr(stride))
      return emitError() << "stride must be a sym expression (symbol, "
                            "constant, or binary), but got: "
                         << stride;
  if (!isSymExpr(offset))
    return emitError() << "offset must be a sym expression (symbol, "
                          "constant, or binary), but got: "
                       << offset;
  if (!strides.empty() && strides.size() != extents.size())
    return emitError() << "strides size (" << strides.size()
                       << ") must match extents size (" << extents.size()
                       << ") or be empty";
  if (!elementType.isIntOrIndexOrFloat() &&
      !mlir::isa<ComplexType>(elementType))
    return emitError() << "element type must be a valid tensor element type, "
                          "but got: "
                       << elementType;
  return success();
}

//===----------------------------------------------------------------------===//
// AxisInfoAttr
//===----------------------------------------------------------------------===//

/// Parse an expression field of the form `, <keyword> = <expr>`.
static ParseResult parseExprField(AsmParser &parser, StringRef keyword,
                                  Attribute &out) {
  if (parser.parseComma() || parser.parseKeyword(keyword) ||
      parser.parseEqual())
    return failure();
  out = parseSymExpr(parser);
  return out ? success() : failure();
}

/// Parse an axis-info body:
///   {name = "n0", extent = e, src_stride = e, dst_stride = e}
/// Shared with PlanAttr's parser.
static AxisInfoAttr parseAxisInfoBody(AsmParser &parser) {
  MLIRContext *ctx = parser.getContext();
  std::string name;
  if (parser.parseLBrace() || parser.parseKeyword("name") ||
      parser.parseEqual() || parser.parseString(&name))
    return {};
  Attribute extent, srcStride, dstStride;
  if (parseExprField(parser, "extent", extent) ||
      parseExprField(parser, "src_stride", srcStride) ||
      parseExprField(parser, "dst_stride", dstStride) || parser.parseRBrace())
    return {};
  return AxisInfoAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      name, extent, srcStride, dstStride);
}

static void printAxisInfoBody(AsmPrinter &printer, AxisInfoAttr axis) {
  printer << "{name = \"" << axis.getName() << "\", extent = ";
  printSymExpr(printer, axis.getExtent());
  printer << ", src_stride = ";
  printSymExpr(printer, axis.getSrcStride());
  printer << ", dst_stride = ";
  printSymExpr(printer, axis.getDstStride());
  printer << "}";
}

Attribute AxisInfoAttr::parse(AsmParser &parser, Type type) {
  if (parser.parseLess())
    return {};
  AxisInfoAttr axis = parseAxisInfoBody(parser);
  if (!axis || parser.parseGreater())
    return {};
  return axis;
}

void AxisInfoAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printAxisInfoBody(printer, *this);
  printer << ">";
}

LogicalResult AxisInfoAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                   StringRef name, Attribute extent,
                                   Attribute srcStride, Attribute dstStride) {
  if (!isSymExpr(extent) || !isSymExpr(srcStride) || !isSymExpr(dstStride))
    return emitError() << "extent, src_stride, and dst_stride must be sym "
                          "expressions (symbol, constant, or binary)";
  return success();
}

//===----------------------------------------------------------------------===//
// PadFillAttr
//===----------------------------------------------------------------------===//

/// Parse a pad-fill body:
///   {dst_axis = 1, lo = e, hi = e, value = 0.0 : f32}
/// Shared with PlanAttr's parser.
static PadFillAttr parsePadFillBody(AsmParser &parser) {
  MLIRContext *ctx = parser.getContext();
  int64_t dstAxis;
  if (parser.parseLBrace() || parser.parseKeyword("dst_axis") ||
      parser.parseEqual() || parser.parseInteger(dstAxis))
    return {};
  Attribute lo, hi;
  if (parseExprField(parser, "lo", lo) || parseExprField(parser, "hi", hi))
    return {};
  TypedAttr value;
  if (parser.parseComma() || parser.parseKeyword("value") ||
      parser.parseEqual() || parser.parseAttribute(value) ||
      parser.parseRBrace())
    return {};
  return PadFillAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      dstAxis, lo, hi, value);
}

static void printPadFillBody(AsmPrinter &printer, PadFillAttr pad) {
  printer << "{dst_axis = " << pad.getDstAxis() << ", lo = ";
  printSymExpr(printer, pad.getLo());
  printer << ", hi = ";
  printSymExpr(printer, pad.getHi());
  printer << ", value = ";
  printer.printAttribute(pad.getValue());
  printer << "}";
}

Attribute PadFillAttr::parse(AsmParser &parser, Type type) {
  if (parser.parseLess())
    return {};
  PadFillAttr pad = parsePadFillBody(parser);
  if (!pad || parser.parseGreater())
    return {};
  return pad;
}

void PadFillAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printPadFillBody(printer, *this);
  printer << ">";
}

LogicalResult PadFillAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  int64_t dstAxis, Attribute lo, Attribute hi,
                                  TypedAttr value) {
  if (dstAxis < 0)
    return emitError() << "dst_axis must be non-negative, but got: " << dstAxis;
  if (!isSymExpr(lo) || !isSymExpr(hi))
    return emitError() << "lo and hi must be sym expressions (symbol, "
                          "constant, or binary)";
  if (!value)
    return emitError() << "value must be a typed attribute";
  return success();
}

//===----------------------------------------------------------------------===//
// DivisibilityAttr
//===----------------------------------------------------------------------===//

Attribute DivisibilityAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  if (parser.parseLess())
    return {};
  Attribute expr = parseSymExpr(parser);
  if (!expr)
    return {};
  int64_t divisor;
  if (parser.parseComma() || parser.parseInteger(divisor) ||
      parser.parseGreater())
    return {};
  return DivisibilityAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      expr, divisor);
}

void DivisibilityAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printSymExpr(printer, getExpr());
  printer << ", " << getDivisor() << ">";
}

LogicalResult
DivisibilityAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         Attribute expr, int64_t divisor) {
  if (!isSymExpr(expr))
    return emitError() << "expr must be a sym expression (symbol, constant, "
                          "or binary), but got: "
                       << expr;
  if (divisor <= 0)
    return emitError() << "divisor must be positive, but got: " << divisor;
  return success();
}

//===----------------------------------------------------------------------===//
// AlignmentAttr
//===----------------------------------------------------------------------===//

Attribute AlignmentAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  int64_t axis, bytes;
  if (parser.parseLess() || parser.parseInteger(axis) || parser.parseComma() ||
      parser.parseInteger(bytes) || parser.parseGreater())
    return {};
  return AlignmentAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      axis, bytes);
}

void AlignmentAttr::print(AsmPrinter &printer) const {
  printer << "<" << getAxis() << ", " << getBytes() << ">";
}

LogicalResult
AlignmentAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                      int64_t axis, int64_t bytes) {
  if (axis < 0)
    return emitError() << "axis must be non-negative, but got: " << axis;
  if (bytes <= 0)
    return emitError() << "bytes must be positive, but got: " << bytes;
  return success();
}

//===----------------------------------------------------------------------===//
// PlanAttr
//===----------------------------------------------------------------------===//

/// Parse `<keyword> = tensor<BODY>` into a descriptor.
static TensorDescAttr parseDescField(AsmParser &parser, StringRef keyword) {
  if (parser.parseKeyword(keyword) || parser.parseEqual() ||
      parser.parseKeyword("tensor") || parser.parseLess())
    return {};
  TensorDescAttr desc = parseTensorDescBody(parser);
  if (!desc || parser.parseGreater())
    return {};
  return desc;
}

/// Parse the optional constraints block:
///   constraints = {divisible(e, k), align(a, b), contiguous = [bools],
///                  no_copy = bool}
/// Items are comma-separated and may appear in any order; divisible/align
/// may repeat.
static ParseResult parseConstraintsBlock(
    AsmParser &parser, SmallVectorImpl<DivisibilityAttr> &divisibility,
    SmallVectorImpl<AlignmentAttr> &alignment,
    SmallVectorImpl<bool> &contiguity, bool &noCopy, bool &runtimePadCheck) {
  MLIRContext *ctx = parser.getContext();
  if (parser.parseLBrace())
    return failure();
  if (succeeded(parser.parseOptionalRBrace()))
    return success();

  auto parseBool = [&](bool &out) -> ParseResult {
    if (succeeded(parser.parseOptionalKeyword("true"))) {
      out = true;
      return success();
    }
    if (succeeded(parser.parseOptionalKeyword("false"))) {
      out = false;
      return success();
    }
    return parser.emitError(parser.getCurrentLocation(),
                            "expected 'true' or 'false'");
  };

  do {
    if (succeeded(parser.parseOptionalKeyword("divisible"))) {
      if (parser.parseLParen())
        return failure();
      Attribute expr = parseSymExpr(parser);
      if (!expr)
        return failure();
      int64_t divisor;
      if (parser.parseComma() || parser.parseInteger(divisor) ||
          parser.parseRParen())
        return failure();
      auto attr = DivisibilityAttr::getChecked(
          [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
          expr, divisor);
      if (!attr)
        return failure();
      divisibility.push_back(attr);
    } else if (succeeded(parser.parseOptionalKeyword("align"))) {
      int64_t axis, bytes;
      if (parser.parseLParen() || parser.parseInteger(axis) ||
          parser.parseComma() || parser.parseInteger(bytes) ||
          parser.parseRParen())
        return failure();
      auto attr = AlignmentAttr::getChecked(
          [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
          axis, bytes);
      if (!attr)
        return failure();
      alignment.push_back(attr);
    } else if (succeeded(parser.parseOptionalKeyword("contiguous"))) {
      if (parser.parseEqual() ||
          parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                         [&]() -> ParseResult {
                                           bool flag;
                                           if (parseBool(flag))
                                             return failure();
                                           contiguity.push_back(flag);
                                           return success();
                                         }))
        return failure();
    } else if (succeeded(parser.parseOptionalKeyword("no_copy"))) {
      if (parser.parseEqual() || parseBool(noCopy))
        return failure();
    } else if (succeeded(parser.parseOptionalKeyword("runtime_pad_check"))) {
      runtimePadCheck = true;
    } else {
      return parser.emitError(parser.getCurrentLocation(),
                              "expected 'divisible', 'align', 'contiguous', "
                              "'no_copy', or 'runtime_pad_check' in "
                              "constraints");
    }
  } while (succeeded(parser.parseOptionalComma()));

  return parser.parseRBrace();
}

Attribute PlanAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  if (parser.parseLess())
    return {};

  // src = tensor<...>, dst = tensor<...>,
  TensorDescAttr src = parseDescField(parser, "src");
  if (!src || parser.parseComma())
    return {};
  TensorDescAttr dst = parseDescField(parser, "dst");
  if (!dst || parser.parseComma())
    return {};

  // perm = [ints],
  SmallVector<int64_t> perm;
  if (parser.parseKeyword("perm") || parser.parseEqual() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       int64_t v;
                                       if (parser.parseInteger(v))
                                         return failure();
                                       perm.push_back(v);
                                       return success();
                                     }) ||
      parser.parseComma())
    return {};

  // axes = [{...}, ...],
  SmallVector<AxisInfoAttr> axes;
  if (parser.parseKeyword("axes") || parser.parseEqual() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       AxisInfoAttr axis =
                                           parseAxisInfoBody(parser);
                                       if (!axis)
                                         return failure();
                                       axes.push_back(axis);
                                       return success();
                                     }) ||
      parser.parseComma())
    return {};

  // Optional: pad_fill = [{...}, ...],
  SmallVector<PadFillAttr> padFill;
  if (succeeded(parser.parseOptionalKeyword("pad_fill"))) {
    if (parser.parseEqual() ||
        parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                       [&]() -> ParseResult {
                                         PadFillAttr pad =
                                             parsePadFillBody(parser);
                                         if (!pad)
                                           return failure();
                                         padFill.push_back(pad);
                                         return success();
                                       }) ||
        parser.parseComma())
      return {};
  }

  // Optional: constraints = {...},
  SmallVector<DivisibilityAttr> divisibility;
  SmallVector<AlignmentAttr> alignment;
  SmallVector<bool> contiguity;
  bool noCopy = false;
  bool runtimePadCheck = false;
  if (succeeded(parser.parseOptionalKeyword("constraints"))) {
    if (parser.parseEqual() ||
        parseConstraintsBlock(parser, divisibility, alignment, contiguity,
                              noCopy, runtimePadCheck) ||
        parser.parseComma())
      return {};
  }

  // inverse = affine_map<...>
  AffineMapAttr inverse;
  if (parser.parseKeyword("inverse") || parser.parseEqual() ||
      parser.parseAttribute(inverse) || parser.parseGreater())
    return {};

  // Degradation path: an undecidable pad range marks the plan as
  // requiring a runtime check instead of rejecting.
  for (PadFillAttr pad : padFill)
    if (provePadRange(pad, axes, dst) == Proof::Unknown)
      runtimePadCheck = true;

  return PlanAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx, src,
      dst, DenseI64ArrayAttr::get(ctx, perm), axes, padFill, divisibility,
      alignment, DenseBoolArrayAttr::get(ctx, contiguity), noCopy,
      runtimePadCheck, inverse);
}

void PlanAttr::print(AsmPrinter &printer) const {
  printer << "<src = tensor<";
  printTensorDescBody(printer, getSrc());
  printer << ">, dst = tensor<";
  printTensorDescBody(printer, getDst());
  printer << ">, perm = [";
  llvm::interleaveComma(getPerm().asArrayRef(), printer);
  printer << "], axes = [";
  llvm::interleaveComma(getAxes(), printer, [&](AxisInfoAttr axis) {
    printAxisInfoBody(printer, axis);
  });
  printer << "]";

  if (!getPadFill().empty()) {
    printer << ", pad_fill = [";
    llvm::interleaveComma(getPadFill(), printer, [&](PadFillAttr pad) {
      printPadFillBody(printer, pad);
    });
    printer << "]";
  }

  bool hasConstraints = !getDivisibility().empty() || !getAlignment().empty() ||
                        !getContiguity().empty() || getNoCopy() ||
                        getRuntimePadCheck();
  if (hasConstraints) {
    printer << ", constraints = {";
    bool first = true;
    auto comma = [&]() {
      if (!first)
        printer << ", ";
      first = false;
    };
    for (DivisibilityAttr div : getDivisibility()) {
      comma();
      printer << "divisible(";
      printSymExpr(printer, div.getExpr());
      printer << ", " << div.getDivisor() << ")";
    }
    for (AlignmentAttr align : getAlignment()) {
      comma();
      printer << "align(" << align.getAxis() << ", " << align.getBytes() << ")";
    }
    if (!getContiguity().empty()) {
      comma();
      printer << "contiguous = [";
      llvm::interleaveComma(
          getContiguity().asArrayRef(), printer,
          [&](bool flag) { printer << (flag ? "true" : "false"); });
      printer << "]";
    }
    comma();
    printer << "no_copy = " << (getNoCopy() ? "true" : "false");
    if (getRuntimePadCheck()) {
      comma();
      printer << "runtime_pad_check";
    }
    printer << "}";
  }

  printer << ", inverse = ";
  printer.printAttribute(getInverse());
  printer << ">";
}

LogicalResult PlanAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, TensorDescAttr src,
    TensorDescAttr dst, DenseI64ArrayAttr perm, ArrayRef<AxisInfoAttr> axes,
    ArrayRef<PadFillAttr> padFill, ArrayRef<DivisibilityAttr> divisibility,
    ArrayRef<AlignmentAttr> alignment, DenseBoolArrayAttr contiguity,
    bool noCopy, bool runtimePadCheck, AffineMapAttr inverse) {
  if (!src || !dst)
    return emitError() << "src and dst descriptors are required";
  if (!perm)
    return emitError() << "perm is required";
  if (perm.size() != static_cast<int64_t>(axes.size()))
    return emitError() << "perm size (" << perm.size()
                       << ") must match number of axes (" << axes.size() << ")";
  if (contiguity && !contiguity.empty() &&
      contiguity.size() != static_cast<int64_t>(axes.size()))
    return emitError() << "contiguity size (" << contiguity.size()
                       << ") must match number of axes (" << axes.size()
                       << ") or be empty";
  if (!inverse)
    return emitError() << "inverse map is required";
  if (dst.getExtents().size() != axes.size())
    return emitError() << "dst rank (" << dst.getExtents().size()
                       << ") must match number of axes (" << axes.size() << ")";

  // --- A3: pad widths (tensor.pad convention: lo/hi are leading/trailing
  // pad counts; extent + lo + hi must equal the dst extent) ---
  for (PadFillAttr pad : padFill) {
    int64_t axis = pad.getDstAxis();
    if (axis >= static_cast<int64_t>(axes.size()))
      return emitError() << "pad dst_axis (" << axis << ") is out of range for "
                         << axes.size() << " axes";
    MLIRContext *ctx = pad.getContext();
    Attribute zero = sym::ConstantExprAttr::get(ctx, 0);
    if (proveLessEqual(zero, pad.getLo()) == Proof::Disproven)
      return emitError() << "pad lo for dst_axis " << axis
                         << " is provably negative: " << pad.getLo();
    if (proveLessEqual(zero, pad.getHi()) == Proof::Disproven)
      return emitError() << "pad hi for dst_axis " << axis
                         << " is provably negative: " << pad.getHi();
    Attribute sum = sym::getSimplifiedBinaryExpr(
        ctx, sym::SymbolicExprOp::Add,
        sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Add,
                                     axes[axis].getExtent(), pad.getLo()),
        pad.getHi());
    Proof relation = proveEqual(sum, dst.getExtents()[axis]);
    if (relation == Proof::Disproven)
      return emitError() << "pad on dst_axis " << axis
                         << " is inconsistent: extent + lo + hi must equal "
                            "the dst extent, but "
                         << sum << " != " << dst.getExtents()[axis];
    if (relation == Proof::Unknown && !runtimePadCheck)
      return emitError() << "pad range for dst_axis " << axis
                         << " is not provable; set runtime_pad_check";
  }

  // --- A3/A4: alignment constraints must reference a real axis (also keeps
  // the wire encoder's u32 narrowing provably lossless) ---
  for (AlignmentAttr alignmentEntry : alignment)
    if (alignmentEntry.getAxis() >= static_cast<int64_t>(axes.size()))
      return emitError() << "alignment axis (" << alignmentEntry.getAxis()
                         << ") is out of range for " << axes.size() << " axes";

  // --- A3: perm must be a bijection on [0, axes.size()) ---
  {
    SmallVector<bool> seen(axes.size(), false);
    for (int64_t value : perm.asArrayRef()) {
      if (value < 0 || value >= static_cast<int64_t>(axes.size()) ||
          seen[value])
        return emitError() << "perm is not a permutation of [0, " << axes.size()
                           << "): value " << value
                           << " is duplicated or out of range";
      seen[value] = true;
    }
  }

  // --- A3: inverse is square on the axes space ---
  AffineMap inverseMap = inverse.getValue();
  if (inverseMap.getNumDims() != axes.size() ||
      inverseMap.getNumResults() != axes.size())
    return emitError() << "inverse map must be square on the axes space: "
                       << "expected " << axes.size() << " dims and "
                       << axes.size() << " results, got "
                       << inverseMap.getNumDims() << " and "
                       << inverseMap.getNumResults();

  // --- A3: pure-permutation plans must have a matching inverse.
  // Floordiv-style inverses are not permutations; for those only the
  // arity checks above apply (full bijectivity checking for such plans
  // needs P1b's composition algebra). ---
  if (!axes.empty() && inverseMap.isPermutation()) {
    AffineMap forward =
        AffineMap::getPermutationMap(perm.asArrayRef(), inverse.getContext());
    if (inverseMap != inversePermutation(forward))
      return emitError()
             << "inverse permutation does not invert perm; expected "
             << AffineMapAttr::get(inversePermutation(forward));
  }

  // --- A3: direct axis order — per-axis dst_stride ---
  {
    SmallVector<Attribute> dstStrides;
    if (!dst.getStrides().empty())
      dstStrides.assign(dst.getStrides().begin(), dst.getStrides().end());
    else
      dstStrides = canonicalRowMajorStrides(dst.getExtents(), dst.getContext());
    for (size_t k = 0; k < axes.size(); ++k)
      if (proveEqual(axes[k].getDstStride(), dstStrides[k]) == Proof::Disproven)
        return emitError() << "axis " << k
                           << " dst_stride provably disagrees with the dst "
                              "descriptor: "
                           << axes[k].getDstStride() << " vs " << dstStrides[k];
  }

  // --- A3: contiguity[k] asserts unit source stride ---
  if (contiguity && !contiguity.empty()) {
    Attribute one = sym::ConstantExprAttr::get(dst.getContext(), 1);
    for (int64_t k = 0; k < contiguity.size(); ++k)
      if (contiguity.asArrayRef()[k] &&
          proveEqual(axes[k].getSrcStride(), one) == Proof::Disproven)
        return emitError() << "contiguity[" << k
                           << "] asserts unit src_stride, but axis " << k
                           << " has src_stride " << axes[k].getSrcStride();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ParamBindingAttr
//===----------------------------------------------------------------------===//
//
// Assembly: #reloc.binding<"name" : [extents], elementType>

Attribute ParamBindingAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  std::string name;
  SmallVector<Attribute> extents;
  Type elementType;
  if (parser.parseLess() || parser.parseString(&name) || parser.parseColon() ||
      parseExprList(parser, extents) || parser.parseComma() ||
      parser.parseType(elementType) || parser.parseGreater())
    return {};
  return ParamBindingAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      name, extents, elementType);
}

void ParamBindingAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printer.printString(getName());
  printer << " : ";
  printExprList(printer, getExtents());
  printer << ", " << getElementType() << ">";
}

LogicalResult
ParamBindingAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         StringRef name, ArrayRef<Attribute> extents,
                         Type elementType) {
  if (name.empty())
    return emitError() << "binding name must not be empty";
  if (extents.size() > 1)
    return emitError() << "binding extents must have rank 0 or 1, but got "
                          "rank "
                       << extents.size();
  for (Attribute extent : extents)
    if (!isSymExpr(extent))
      return emitError() << "binding extent must be a sym expression "
                            "(symbol, constant, or binary), but got: "
                         << extent;
  if (!elementType.isIntOrFloat())
    return emitError() << "binding element type must be an integer or float "
                          "type, but got: "
                       << elementType;
  return success();
}

//===----------------------------------------------------------------------===//
// ValueStageAttr (C2, issue #142)
//===----------------------------------------------------------------------===//
//
// Assembly: #reloc.stage<transform policy : in -> out, shape = [exprs]
//                        (, scale = attr)? (, zero_point = attr)?
//                        (, axis = N)? (, channel = affine-map)?>

Attribute ValueStageAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  if (parser.parseLess())
    return {};
  llvm::SMLoc loc = parser.getCurrentLocation();
  StringRef keyword;
  if (parser.parseKeyword(&keyword))
    return {};
  std::optional<ValueTransform> transform = symbolizeValueTransform(keyword);
  if (!transform) {
    parser.emitError(loc) << "unknown value transform '" << keyword << "'";
    return {};
  }
  loc = parser.getCurrentLocation();
  if (parser.parseKeyword(&keyword))
    return {};
  std::optional<NumericPolicy> policy = symbolizeNumericPolicy(keyword);
  if (!policy) {
    parser.emitError(loc) << "unknown numerical policy '" << keyword << "'";
    return {};
  }
  Type inputType, outputType;
  SmallVector<Attribute> shape;
  if (parser.parseColon() || parser.parseType(inputType) ||
      parser.parseArrow() || parser.parseType(outputType) ||
      parser.parseComma() || parser.parseKeyword("shape") ||
      parser.parseEqual() || parseExprList(parser, shape))
    return {};
  Attribute scale, zeroPoint;
  int64_t axis = -1;
  AffineMap channel;
  while (succeeded(parser.parseOptionalComma())) {
    if (succeeded(parser.parseOptionalKeyword("scale"))) {
      if (parser.parseEqual() || parser.parseAttribute(scale))
        return {};
    } else if (succeeded(parser.parseOptionalKeyword("zero_point"))) {
      if (parser.parseEqual() || parser.parseAttribute(zeroPoint))
        return {};
    } else if (succeeded(parser.parseOptionalKeyword("axis"))) {
      if (parser.parseEqual() || parser.parseInteger(axis))
        return {};
    } else if (succeeded(parser.parseOptionalKeyword("channel"))) {
      if (parser.parseEqual() || parser.parseAffineMap(channel))
        return {};
    } else {
      parser.emitError(parser.getCurrentLocation(),
                       "expected 'scale', 'zero_point', 'axis', or 'channel'");
      return {};
    }
  }
  if (parser.parseGreater())
    return {};
  return ValueStageAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      *transform, *policy, inputType, outputType, shape, scale, zeroPoint, axis,
      channel);
}

void ValueStageAttr::print(AsmPrinter &printer) const {
  printer << "<" << stringifyValueTransform(getTransform()) << " "
          << stringifyNumericPolicy(getPolicy()) << " : " << getInputType()
          << " -> " << getOutputType() << ", shape = ";
  printExprList(printer, getShape());
  if (getScale()) {
    printer << ", scale = ";
    printer.printAttribute(getScale());
  }
  if (getZeroPoint()) {
    printer << ", zero_point = ";
    printer.printAttribute(getZeroPoint());
  }
  if (getAxis() >= 0)
    printer << ", axis = " << getAxis();
  if (getChannel()) {
    // Inline affine-map syntax (no #map aliasing: this is a map, not an
    // AffineMapAttr).
    printer << ", channel = " << getChannel();
  }
  printer << ">";
}

LogicalResult
ValueStageAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       ValueTransform transform, NumericPolicy policy,
                       Type inputType, Type outputType,
                       ArrayRef<Attribute> shape, Attribute scale,
                       Attribute zeroPoint, int64_t axis, AffineMap channel) {
  if (shape.empty())
    return emitError() << "stage shape must have rank at least 1";
  for (Attribute extent : shape)
    if (!isSymExpr(extent))
      return emitError() << "stage shape entry must be a sym expression "
                            "(symbol, constant, or binary), but got: "
                         << extent;
  if (!inputType || !outputType)
    return emitError() << "stage input and output types are required";
  if (failed(verifyValueTransformSignature(emitError, transform, policy,
                                           inputType, outputType)))
    return failure();
  if (transform == ValueTransform::Cast) {
    if (scale || zeroPoint || axis >= 0 || channel)
      return emitError() << "cast stages carry no parameters";
    return success();
  }
  if (!scale)
    return emitError() << stringifyValueTransform(transform)
                       << " stages require a scale";
  if (axis < -1)
    return emitError() << "axis must be -1 (per tensor) or a channel axis, "
                          "but got "
                       << axis;
  std::optional<int64_t> channelAxis;
  if (axis >= 0)
    channelAxis = axis;
  if (failed(verifyQuantizationParameters(emitError, shape, scale, zeroPoint,
                                          channelAxis, policy)))
    return failure();
  if (axis >= 0 && !channel)
    return emitError() << "per-channel stage requires a channel map";
  if (channel && axis < 0)
    return emitError() << "channel map requires a channel axis";
  if (channel && channel.getNumResults() != 1)
    return emitError() << "channel map must have exactly one result";
  return success();
}

//===----------------------------------------------------------------------===//
// TypedFillAttr (C2)
//===----------------------------------------------------------------------===//
//
// Fields: dst_axis = N, stage = M, value = typed-attr. Standalone form wraps
// them in <>, the typed plan's fills list in {}.

static ParseResult parseTypedFillFields(AsmParser &parser, int64_t &dstAxis,
                                        int64_t &stage, TypedAttr &value) {
  return failure(parser.parseKeyword("dst_axis") || parser.parseEqual() ||
                 parser.parseInteger(dstAxis) || parser.parseComma() ||
                 parser.parseKeyword("stage") || parser.parseEqual() ||
                 parser.parseInteger(stage) || parser.parseComma() ||
                 parser.parseKeyword("value") || parser.parseEqual() ||
                 parser.parseAttribute(value));
}

static TypedFillAttr parseTypedFillBody(AsmParser &parser) {
  int64_t dstAxis, stage;
  TypedAttr value;
  if (parser.parseLBrace() ||
      parseTypedFillFields(parser, dstAxis, stage, value) ||
      parser.parseRBrace())
    return {};
  return TypedFillAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); },
      parser.getContext(), dstAxis, stage, value);
}

static void printTypedFillFields(AsmPrinter &printer, TypedFillAttr fill) {
  printer << "dst_axis = " << fill.getDstAxis()
          << ", stage = " << fill.getStage() << ", value = ";
  printer.printAttribute(fill.getValue());
}

Attribute TypedFillAttr::parse(AsmParser &parser, Type type) {
  int64_t dstAxis, stage;
  TypedAttr value;
  if (parser.parseLess() ||
      parseTypedFillFields(parser, dstAxis, stage, value) ||
      parser.parseGreater())
    return {};
  return TypedFillAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); },
      parser.getContext(), dstAxis, stage, value);
}

void TypedFillAttr::print(AsmPrinter &printer) const {
  printer << "<";
  printTypedFillFields(printer, *this);
  printer << ">";
}

LogicalResult
TypedFillAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                      int64_t dstAxis, int64_t stage, TypedAttr value) {
  if (dstAxis < 0)
    return emitError() << "dst_axis must be non-negative, but got: " << dstAxis;
  if (stage < 0)
    return emitError() << "stage must be non-negative, but got: " << stage;
  if (!value)
    return emitError() << "value must be a typed attribute";
  return success();
}

//===----------------------------------------------------------------------===//
// TypedPlanAttr (C2)
//===----------------------------------------------------------------------===//

/// Product of a shape's extents, parse-style simplified.
static Attribute extentProduct(ArrayRef<Attribute> extents, MLIRContext *ctx) {
  Attribute product = sym::ConstantExprAttr::get(ctx, 1);
  for (Attribute extent : extents)
    product = sym::getSimplifiedBinaryExpr(ctx, sym::SymbolicExprOp::Mul,
                                           product, extent);
  return product;
}

/// Fused-fill equality: attribute identity, or both NaN (payload is outside
/// conformance, docs/reloc-typed-semantics.md).
static bool sameFill(TypedAttr lhs, TypedAttr rhs) {
  if (lhs == rhs)
    return true;
  auto lhsFloat = dyn_cast<FloatAttr>(lhs);
  auto rhsFloat = dyn_cast<FloatAttr>(rhs);
  return lhsFloat && rhsFloat && lhsFloat.getType() == rhsFloat.getType() &&
         lhsFloat.getValue().isNaN() && rhsFloat.getValue().isNaN();
}

Attribute TypedPlanAttr::parse(AsmParser &parser, Type type) {
  MLIRContext *ctx = parser.getContext();
  if (parser.parseLess())
    return {};
  TensorDescAttr source = parseDescField(parser, "source");
  if (!source || parser.parseComma())
    return {};
  TensorDescAttr result = parseDescField(parser, "result");
  if (!result || parser.parseComma())
    return {};
  SmallVector<Attribute> symbols;
  if (succeeded(parser.parseOptionalKeyword("symbols"))) {
    if (parser.parseEqual() ||
        parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                       [&]() -> ParseResult {
                                         std::string name;
                                         if (parser.parseString(&name))
                                           return failure();
                                         symbols.push_back(
                                             StringAttr::get(ctx, name));
                                         return success();
                                       }) ||
        parser.parseComma())
      return {};
  }
  PlanAttr layout;
  if (parser.parseKeyword("layout") || parser.parseEqual() ||
      parser.parseAttribute(layout) || parser.parseComma())
    return {};
  SmallVector<ValueStageAttr> stages;
  if (parser.parseKeyword("stages") || parser.parseEqual() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     [&]() -> ParseResult {
                                       ValueStageAttr stage;
                                       if (parser.parseAttribute(stage))
                                         return failure();
                                       stages.push_back(stage);
                                       return success();
                                     }))
    return {};
  SmallVector<TypedFillAttr> fills;
  if (succeeded(parser.parseOptionalComma())) {
    if (parser.parseKeyword("fills") || parser.parseEqual() ||
        parser.parseCommaSeparatedList(
            AsmParser::Delimiter::Square, [&]() -> ParseResult {
              TypedFillAttr fill = parseTypedFillBody(parser);
              if (!fill)
                return failure();
              fills.push_back(fill);
              return success();
            }))
      return {};
  }
  if (parser.parseGreater())
    return {};
  return TypedPlanAttr::getChecked(
      [&]() { return parser.emitError(parser.getCurrentLocation()); }, ctx,
      source, result, ArrayAttr::get(ctx, symbols), layout, stages, fills);
}

void TypedPlanAttr::print(AsmPrinter &printer) const {
  printer << "<source = tensor<";
  printTensorDescBody(printer, getSource());
  printer << ">, result = tensor<";
  printTensorDescBody(printer, getResult());
  printer << ">";
  if (!getSymbols().empty()) {
    printer << ", symbols = [";
    llvm::interleaveComma(getSymbols(), printer, [&](Attribute symbol) {
      printer.printAttribute(symbol);
    });
    printer << "]";
  }
  printer << ", layout = ";
  printer.printAttribute(getLayout());
  printer << ", stages = [";
  llvm::interleaveComma(getStages(), printer, [&](ValueStageAttr stage) {
    printer.printAttribute(stage);
  });
  printer << "]";
  if (!getFills().empty()) {
    printer << ", fills = [";
    llvm::interleaveComma(getFills(), printer, [&](TypedFillAttr fill) {
      printer << "{";
      printTypedFillFields(printer, fill);
      printer << "}";
    });
    printer << "]";
  }
  printer << ">";
}

LogicalResult TypedPlanAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, TensorDescAttr source,
    TensorDescAttr result, ArrayAttr symbols, PlanAttr layout,
    ArrayRef<ValueStageAttr> stages, ArrayRef<TypedFillAttr> fills) {
  if (!source || !result || !layout || !symbols)
    return emitError() << "source, result, symbols and layout are required";
  for (Attribute symbol : symbols)
    if (!isa<StringAttr>(symbol))
      return emitError() << "symbols must be strings, but got: " << symbol;
  if (stages.empty())
    return emitError() << "typed plan needs at least one value stage; "
                          "layout-only chains use #reloc.plan";
  for (ValueStageAttr stage : stages)
    if (!stage)
      return emitError() << "stages must be #reloc.stage attributes";
  for (TypedFillAttr fill : fills)
    if (!fill)
      return emitError() << "fills must be typed fill entries";
  MLIRContext *ctx = source.getContext();
  Type sourceElement = source.getElementType();
  Type resultElement = result.getElementType();

  // --- the layout plan maps the source descriptor onto the result ---
  if (layout.getSrc().getElementType() != sourceElement)
    return emitError() << "layout source element type ("
                       << layout.getSrc().getElementType()
                       << ") must match the typed plan source ("
                       << sourceElement << ")";
  if (layout.getDst().getElementType() != resultElement)
    return emitError() << "layout destination element type ("
                       << layout.getDst().getElementType()
                       << ") must match the typed plan result ("
                       << resultElement << ")";
  ArrayRef<Attribute> layoutSrc = layout.getSrc().getExtents();
  ArrayRef<Attribute> layoutDst = layout.getDst().getExtents();
  if (layoutSrc.size() != source.getExtents().size())
    return emitError() << "layout source rank (" << layoutSrc.size()
                       << ") must match the typed plan source rank ("
                       << source.getExtents().size() << ")";
  for (size_t k = 0; k < layoutSrc.size(); ++k)
    if (proveEqual(layoutSrc[k], source.getExtents()[k]) == Proof::Disproven)
      return emitError() << "layout source dimension " << k
                         << " provably disagrees with the typed plan source";
  // Canonicalized layouts collapse dst axes: accept a rank change when the
  // element counts do not provably disagree (the plan_result rule).
  if (layoutDst.size() == result.getExtents().size()) {
    for (size_t k = 0; k < layoutDst.size(); ++k)
      if (proveEqual(layoutDst[k], result.getExtents()[k]) == Proof::Disproven)
        return emitError() << "layout destination dimension " << k
                           << " provably disagrees with the typed plan result";
  } else if (proveEqual(extentProduct(layoutDst, ctx),
                        extentProduct(result.getExtents(), ctx)) ==
             Proof::Disproven) {
    return emitError() << "layout destination element count provably "
                          "disagrees with the typed plan result";
  }

  // --- the stages form a type chain from the source to the result ---
  if (stages.front().getInputType() != sourceElement)
    return emitError() << "stage 0 consumes " << stages.front().getInputType()
                       << " but the typed plan source is " << sourceElement;
  for (size_t k = 1; k < stages.size(); ++k)
    if (stages[k].getInputType() != stages[k - 1].getOutputType())
      return emitError() << "stage " << k << " consumes "
                         << stages[k].getInputType() << " but stage " << k - 1
                         << " produces " << stages[k - 1].getOutputType();
  if (stages.back().getOutputType() != resultElement)
    return emitError() << "stage " << stages.size() - 1 << " produces "
                       << stages.back().getOutputType()
                       << " but the typed plan result is " << resultElement;

  // --- channel maps are written over the logical result coordinates ---
  size_t rank = result.getExtents().size();
  for (auto [k, stage] : llvm::enumerate(stages)) {
    AffineMap channel = stage.getChannel();
    if (!channel)
      continue;
    if (channel.getNumDims() != rank)
      return emitError() << "stage " << k << " channel map has "
                         << channel.getNumDims()
                         << " dims but the typed plan result has rank " << rank;
    if (channel.getNumSymbols() != symbols.size())
      return emitError() << "stage " << k << " channel map has "
                         << channel.getNumSymbols()
                         << " symbols but the typed plan declares "
                         << symbols.size();
  }

  // --- every fill resolves to a layout pad, enters at a real stage with the
  // stage's dtype, and folds to the fused fill the layout carries ---
  auto findPad = [&](int64_t dstAxis) -> PadFillAttr {
    for (PadFillAttr pad : layout.getPadFill())
      if (pad.getDstAxis() == dstAxis)
        return pad;
    return {};
  };
  for (TypedFillAttr fill : fills) {
    PadFillAttr pad = findPad(fill.getDstAxis());
    if (!pad)
      return emitError() << "fill on dst_axis " << fill.getDstAxis()
                         << " has no matching layout pad_fill entry";
    if (fill.getStage() > static_cast<int64_t>(stages.size()))
      return emitError() << "fill on dst_axis " << fill.getDstAxis()
                         << " enters at stage " << fill.getStage()
                         << " but the plan has " << stages.size() << " stages";
    Type entryType = fill.getStage() == 0
                         ? sourceElement
                         : stages[fill.getStage() - 1].getOutputType();
    if (fill.getValue().getType() != entryType)
      return emitError() << "fill on dst_axis " << fill.getDstAxis()
                         << " enters at stage " << fill.getStage() << " as "
                         << entryType << " but has type "
                         << fill.getValue().getType();
    TypedAttr folded = fill.getValue();
    for (size_t k = static_cast<size_t>(fill.getStage()); k < stages.size();
         ++k) {
      folded = foldFillThroughStage(folded, stages[k]);
      if (!folded)
        return emitError() << "fill on dst_axis " << fill.getDstAxis()
                           << " cannot be folded through stage " << k
                           << " (per-channel or runtime parameters)";
    }
    if (pad.getValue().getType() != resultElement)
      return emitError() << "layout pad_fill on dst_axis " << pad.getDstAxis()
                         << " must carry the result element type "
                         << resultElement << ", but got "
                         << pad.getValue().getType();
    if (!sameFill(folded, pad.getValue()))
      return emitError() << "fill on dst_axis " << fill.getDstAxis()
                         << " folds to " << folded
                         << " but the layout pad_fill carries "
                         << pad.getValue();
  }
  for (PadFillAttr pad : layout.getPadFill()) {
    bool found = false;
    for (TypedFillAttr fill : fills)
      found |= fill.getDstAxis() == pad.getDstAxis();
    if (!found)
      return emitError() << "layout pad_fill on dst_axis " << pad.getDstAxis()
                         << " has no typed fill entry";
  }

  // --- a value program is never a view ---
  if (layout.getNoCopy())
    return emitError() << "a typed plan is never a pure view: layout no_copy "
                          "must be false";
  return success();
}

//===----------------------------------------------------------------------===//
// TableGen'd Enum Definitions
//===----------------------------------------------------------------------===//

#include "RelocEnums.cpp.inc"

//===----------------------------------------------------------------------===//
// RelocDialect attribute registration
//===----------------------------------------------------------------------===//
//
// Defined here (rather than in RelocDialect.cpp's initialize()) because
// addAttributes<...>() requires the generated attribute storage classes to
// be complete in the same translation unit; this file is the only one that
// includes RelocAttributes.cpp.inc under GET_ATTRDEF_CLASSES.

void RelocDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "RelocAttributes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// TableGen'd Attribute Definitions
//===----------------------------------------------------------------------===//

#define GET_ATTRDEF_CLASSES
#include "RelocAttributes.cpp.inc"
