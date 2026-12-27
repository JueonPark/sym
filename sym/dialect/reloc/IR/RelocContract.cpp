//===- RelocContract.cpp - Relocation function binding contracts ----------===//

#include "RelocDialect.h"
#include "SymUtils.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::reloc;

Attribute GuardAttr::parse(AsmParser &parser, Type) {
  auto loc = parser.getCurrentLocation();
  StringRef predicate;
  if (parser.parseLess() || parser.parseKeyword(&predicate) ||
      parser.parseComma())
    return {};
  Attribute lhs = sym::parseSymExpr(parser);
  if (!lhs || parser.parseComma())
    return {};
  Attribute rhs = sym::parseSymExpr(parser);
  if (!rhs || parser.parseGreater())
    return {};
  return getChecked([&]() { return parser.emitError(loc); },
                    parser.getContext(), predicate, lhs, rhs);
}

void GuardAttr::print(AsmPrinter &printer) const {
  printer << "<" << getPredicate() << ", ";
  sym::printSymExpr(printer, getLhs());
  printer << ", ";
  sym::printSymExpr(printer, getRhs());
  printer << ">";
}

LogicalResult GuardAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                StringRef predicate, Attribute lhs,
                                Attribute rhs) {
  if (predicate != "eq" && predicate != "le" && predicate != "lt")
    return emitError() << "expected eq, le or lt guard predicate";
  if (!sym::isSymExpr(lhs) || !sym::isSymExpr(rhs))
    return emitError() << "expected two symbolic integer expressions";
  auto a = dyn_cast<sym::ConstantExprAttr>(lhs);
  auto b = dyn_cast<sym::ConstantExprAttr>(rhs);
  if (a && b &&
      !(predicate == "eq"   ? a.getValue() == b.getValue()
        : predicate == "le" ? a.getValue() <= b.getValue()
                            : a.getValue() < b.getValue()))
    return emitError() << "statically false binding guard";
  return success();
}

namespace {
using Symbols = llvm::SmallSet<StringRef, 8>;

LogicalResult checkExpr(Attribute expr, const Symbols &sources,
                        function_ref<InFlightDiagnostic()> emitError) {
  if (auto sym = dyn_cast<sym::SymbolExprAttr>(expr)) {
    if (!sources.contains(sym.getName()))
      return emitError() << "no input extent binds symbol " << sym.getName();
  } else if (auto bin = dyn_cast<sym::BinaryExprAttr>(expr)) {
    if (bin.getOpcode() == sym::SymbolicExprOp::Div ||
        bin.getOpcode() == sym::SymbolicExprOp::Mod) {
      auto divisor = dyn_cast<sym::ConstantExprAttr>(bin.getRhs());
      if (!divisor || divisor.getValue() <= 0)
        return emitError() << "binding divisor must be a positive constant";
    }
    if (failed(checkExpr(bin.getLhs(), sources, emitError)) ||
        failed(checkExpr(bin.getRhs(), sources, emitError)))
      return failure();
  }
  return success();
}

LogicalResult checkLayout(TensorDescAttr desc, bool writable,
                          const Symbols &sources,
                          function_ref<InFlightDiagnostic()> emitError) {
  Type type = desc.getElementType();
  if (!type.isF32() && !type.isF16() && !type.isBF16() &&
      !type.isSignlessInteger(8) && !type.isSignlessInteger(32) &&
      !type.isSignlessInteger(64))
    return emitError() << "unsupported binding element type " << type;
  if (desc.getExtents().empty())
    return emitError() << "binding descriptors require positive rank";
  auto check = [&](Attribute expr, int64_t min) -> LogicalResult {
    if (auto c = dyn_cast<sym::ConstantExprAttr>(expr); c && c.getValue() < min)
      return emitError()
             << "expected positive extents and nonnegative strides and offset";
    return checkExpr(expr, sources, emitError);
  };
  // Check lower bounds on the footprint and the same sufficient write
  // separation condition used by the binder. Dynamic axes are checked again
  // with concrete sizes and strides at binding.
  int64_t width = type.getIntOrFloatBitWidth() / 8;
  int64_t elements = 1;
  for (auto extent : desc.getExtents()) {
    if (failed(check(extent, 1)))
      return failure();
    if (auto n = dyn_cast<sym::ConstantExprAttr>(extent);
        n && llvm::MulOverflow(elements, n.getValue(), elements))
      return emitError() << "binding element count overflows i64";
  }
  SmallVector<std::pair<int64_t, int64_t>> axes;
  for (auto [axis, stride] : llvm::enumerate(desc.getStrides())) {
    if (failed(check(stride, 0)))
      return failure();
    auto size = dyn_cast<sym::ConstantExprAttr>(desc.getExtents()[axis]);
    auto step = dyn_cast<sym::ConstantExprAttr>(stride);
    if (size && step && size.getValue() > 1)
      axes.emplace_back(step.getValue(), size.getValue());
  }
  llvm::sort(axes);
  int64_t span = desc.getStrides().empty() ? elements : 1;
  for (auto [stride, size] : axes) {
    if (writable && stride < span)
      return emitError() << "cannot prove non-overlapping output strides";
    int64_t distance;
    if (llvm::MulOverflow(size - 1, stride, distance) ||
        llvm::AddOverflow(span, distance, span))
      return emitError() << "binding storage span overflows i64";
  }
  if (failed(check(desc.getOffset(), 0)))
    return failure();
  if (auto offset = dyn_cast<sym::ConstantExprAttr>(desc.getOffset());
      offset && llvm::AddOverflow(span, offset.getValue(), span))
    return emitError() << "binding storage span overflows i64";
  int64_t bytes;
  if (llvm::MulOverflow(std::max(span, elements), width, bytes))
    return emitError() << "binding byte count overflows i64";
  return success();
}
} // namespace

LogicalResult ContractAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                   ArrayAttr inputs, ArrayAttr outputs,
                                   ArrayAttr guards) {
  if (inputs.empty() || outputs.empty())
    return emitError()
           << "expected at least one input and one output descriptor";
  // Collect all direct sources before checking expressions. An input's
  // stride or a derived extent can depend on a later argument.
  Symbols sources;
  for (auto attr : inputs) {
    auto desc = dyn_cast<TensorDescAttr>(attr);
    if (!desc)
      return emitError() << "expected an input tensor descriptor";
    for (Attribute extent : desc.getExtents())
      if (auto symbol = dyn_cast<sym::SymbolExprAttr>(extent))
        sources.insert(symbol.getName());
  }
  for (auto attr : inputs)
    if (failed(
            checkLayout(cast<TensorDescAttr>(attr), false, sources, emitError)))
      return failure();
  for (auto attr : outputs) {
    auto desc = dyn_cast<TensorDescAttr>(attr);
    if (!desc)
      return emitError() << "expected an output tensor descriptor";
    if (failed(checkLayout(desc, true, sources, emitError)))
      return failure();
  }
  for (auto attr : guards) {
    auto guard = dyn_cast<GuardAttr>(attr);
    if (!guard)
      return emitError() << "expected a relocation guard";
    if (failed(checkExpr(guard.getLhs(), sources, emitError)) ||
        failed(checkExpr(guard.getRhs(), sources, emitError)))
      return failure();
  }
  return success();
}

bool ContractAttr::hasImplicitLayoutsAndNoGuards() const {
  auto implicit = [](Attribute attr) {
    auto desc = cast<TensorDescAttr>(attr);
    return desc.getStrides().empty() &&
           sym::UnificationSolver::isConstantValue(desc.getOffset(), 0);
  };
  return getGuards().empty() && llvm::all_of(getInputs(), implicit) &&
         llvm::all_of(getOutputs(), implicit);
}

LogicalResult RelocDialect::verifyOperationAttribute(Operation *op,
                                                     NamedAttribute attr) {
  // The v0 layout plan moves whole bytes. Preserve the logical Torch type
  // without either bit-packing bool or giving uint8 signed arithmetic.
  if (attr.getName() == "reloc.storage_dtype") {
    auto name = dyn_cast<StringAttr>(attr.getValue());
    if (!name || (name.getValue() != "bool" && name.getValue() != "uint8"))
      return op->emitOpError("expected bool or uint8 storage dtype");
    auto byteTensor = [](TypeRange types) {
      if (types.size() != 1)
        return false;
      auto tensor = dyn_cast<sym::SymbolicTensorType>(types.front());
      return tensor && tensor.getElementType().isSignlessInteger(8);
    };
    auto fn = dyn_cast<FunctionOpInterface>(op);
    if (!fn || !byteTensor(fn.getArgumentTypes()) ||
        !byteTensor(fn.getResultTypes()))
      return op->emitOpError(
          "expected one i8 input and one i8 result for byte storage");
    return success();
  }
  if (attr.getName() != "reloc.contract")
    return success();
  auto contract = dyn_cast<ContractAttr>(attr.getValue());
  auto function = dyn_cast<FunctionOpInterface>(op);
  if (!contract || !function)
    return op->emitOpError("expected #reloc.contract on a function");
  auto matches = [](ArrayAttr descriptors, TypeRange types) {
    if (descriptors.size() != types.size())
      return false;
    for (auto [attr, type] : llvm::zip_equal(descriptors, types)) {
      auto desc = cast<TensorDescAttr>(attr);
      auto tensor = dyn_cast<sym::SymbolicTensorType>(type);
      if (!tensor || tensor.getElementType() != desc.getElementType() ||
          tensor.getShape() != desc.getExtents())
        return false;
    }
    return true;
  };
  if (!matches(contract.getInputs(), function.getArgumentTypes()) ||
      !matches(contract.getOutputs(), function.getResultTypes()))
    return op->emitOpError(
        "binding descriptors disagree with function signature");
  return success();
}
