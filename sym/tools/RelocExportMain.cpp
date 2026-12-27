//===- RelocExportMain.cpp - Supported layout-plan export
//------------------===//

#include "PlanBuilder.h"
#include "RelocDialect.h"
#include "RelocPasses.h"
#include "RelocSerialization.h"
#include "RelocUtils.h"
#include "SymDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace mlir;
namespace json = llvm::json;

namespace {
llvm::cl::opt<std::string> input(llvm::cl::Positional, llvm::cl::Required,
                                 llvm::cl::desc("INPUT"));
llvm::cl::opt<std::string>
    output("output", llvm::cl::Required,
           llvm::cl::desc("Plan output (must not exist)"));
llvm::cl::opt<std::string>
    manifest("manifest", llvm::cl::Required,
             llvm::cl::desc("JSON output (must not exist)"));
// C3 (issue #143): typed plans are opt-in. The layout-only interface
// (schema 1, wire v0) never encodes a typed value transform, so an old
// consumer that does not know the flag keeps receiving exactly what it did.
llvm::cl::opt<bool> typedPlans(
    "typed",
    llvm::cl::desc("Admit typed value transforms (reloc.cast, reloc.quantize, "
                   "reloc.dequantize). A chain containing one exports as wire "
                   "format v1 with manifest schema 2; a layout-only chain "
                   "exports as wire format v0 with manifest schema 1 either "
                   "way, byte for byte."));
llvm::cl::opt<bool>
    indexedPlans("indexed",
                 llvm::cl::desc("Admit dimension-0 index selection with "
                                "optional cast (wire v2, schema 3)."));
llvm::cl::opt<bool> asyncH2DPlans(
    "async-h2d", llvm::cl::desc("Export pinned uploads (wire v6, schema 13)."));
llvm::cl::opt<bool> d2hPlans(
    "d2h-bytes",
    llvm::cl::desc("Export ordered D2H byte conversion (wire v5, schema 12)."));
llvm::cl::opt<bool> maskedFillPlans(
    "masked-fill",
    llvm::cl::desc("Admit static host masked fill (wire v4, schema 11)."));
llvm::cl::opt<bool> windowPlans(
    "windows",
    llvm::cl::desc(
        "Export static windows and placements (wire v3, schemas 4-7)."));
// Attribution mode (bench/beat_torch): export the raw fold output without
// plan canonicalization. Same transfer, same wire format and manifest; the
// manifest does not record the mode, so consumers that must tell the two
// apart (the frontend's artifact cache) key on the flag themselves.
llvm::cl::opt<bool> noCanonicalize(
    "no-canonicalize",
    llvm::cl::desc("Skip plan canonicalization after folding (measurement "
                   "mode; never the default)."));

// Output paths are exclusively created, never truncated. Only files owned by
// this invocation are cleaned up, including when writing the second file fails.
class Outputs {
public:
  ~Outputs() {
    if (ownsPlan && !keepPlan)
      llvm::sys::fs::remove(output);
    if (ownsManifest && !keepManifest)
      llvm::sys::fs::remove(manifest);
  }
  bool preflight() {
    if (output == manifest || llvm::sys::fs::exists(output) ||
        llvm::sys::fs::exists(manifest)) {
      llvm::errs() << "output paths must be distinct and must not exist\n";
      return false;
    }
    return true;
  }
  bool write(StringRef path, StringRef data, bool &owned) {
    std::error_code ec;
    llvm::raw_fd_ostream stream(path, ec, llvm::sys::fs::CD_CreateNew,
                                llvm::sys::fs::FA_Write,
                                llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "cannot create " << path << ": " << ec.message() << '\n';
      return false;
    }
    owned = true;
    stream << data;
    stream.close();
    if (stream.has_error()) {
      llvm::errs() << "cannot write " << path << ": "
                   << stream.error().message() << '\n';
      stream.clear_error();
      return false;
    }
    return true;
  }
  bool publish(json::Object meta, StringRef blob = {}) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    stream << llvm::formatv("{0:2}\n", json::Value(std::move(meta)));
    if (!blob.empty() && !write(output, blob, ownsPlan))
      return false;
    if (!write(manifest, text, ownsManifest))
      return false;
    keepPlan = ownsPlan;
    keepManifest = true;
    return true;
  }

private:
  bool ownsPlan = false, ownsManifest = false;
  bool keepPlan = false, keepManifest = false;
};

// Schema 1 / wire v0 is the layout-only manifest (R1); schema 2 / wire v1
// describes a typed plan (C3). Unsupported manifests describe no plan and
// always use schema 1 so that every consumer of either interface reads them.
json::Object baseManifest(StringRef status, int64_t schemaVersion = 1,
                          int64_t wireVersion = 0) {
  return json::Object{
      {"schema_version", schemaVersion},
      {"wire_version", wireVersion},
      {"status", status},
      {"compiler", json::Object{{"name", "sym-reloc-export"},
                                {"interface_version", 1},
                                {"llvm_version", LLVM_VERSION_STRING},
                                {"build_identity", SYM_EXPORT_BUILD_ID}}}};
}

// Validate before serialization: the public vocabulary only permits constant,
// positive divisors. Constants already use signed i64 in the sym dialect.
bool supportedExpr(Attribute expr) {
  if (isa<sym::ConstantExprAttr, sym::SymbolExprAttr>(expr))
    return true;
  auto binary = dyn_cast<sym::BinaryExprAttr>(expr);
  if (!binary || !supportedExpr(binary.getLhs()) ||
      !supportedExpr(binary.getRhs()))
    return false;
  if (binary.getOpcode() == sym::SymbolicExprOp::Div ||
      binary.getOpcode() == sym::SymbolicExprOp::Mod) {
    auto divisor = dyn_cast<sym::ConstantExprAttr>(binary.getRhs());
    return divisor && divisor.getValue() > 0;
  }
  return true;
}

json::Value expression(Attribute expr) {
  if (auto c = dyn_cast<sym::ConstantExprAttr>(expr))
    return json::Array{"const", c.getValue()};
  if (auto s = dyn_cast<sym::SymbolExprAttr>(expr))
    return json::Array{"symbol", s.getName()};
  auto b = cast<sym::BinaryExprAttr>(expr);
  auto lhs = expression(b.getLhs());
  auto rhs = expression(b.getRhs());
  switch (b.getOpcode()) {
  case sym::SymbolicExprOp::Add:
    return json::Array{"add", std::move(lhs), std::move(rhs)};
  case sym::SymbolicExprOp::Sub:
    return json::Array{
        "add", std::move(lhs),
        json::Array{"mul", json::Array{"const", -1}, std::move(rhs)}};
  case sym::SymbolicExprOp::Mul:
    return json::Array{"mul", std::move(lhs), std::move(rhs)};
  case sym::SymbolicExprOp::Div:
  case sym::SymbolicExprOp::Mod:
    return json::Array{
        b.getOpcode() == sym::SymbolicExprOp::Div ? "floordiv" : "mod",
        std::move(lhs), cast<sym::ConstantExprAttr>(b.getRhs()).getValue()};
  }
  llvm_unreachable("unknown sym expression opcode");
}

StringRef dtype(Type type) {
  if (type.isF32())
    return "float32";
  if (type.isF16())
    return "float16";
  if (type.isBF16())
    return "bfloat16";
  if (type.isSignlessInteger(8))
    return "int8";
  return {};
}

// Wider integers are valid storage payloads and auxiliary operands.
StringRef descriptorDtype(Type type) {
  if (StringRef name = dtype(type); !name.empty())
    return name;
  if (type.isSignlessInteger(32))
    return "int32";
  if (type.isSignlessInteger(64))
    return "int64";
  return {};
}

json::Object descriptor(sym::SymbolicTensorType type) {
  json::Array shape, strides;
  // Build dense strides using JSON, avoiding signed overflow from multiplying
  // static extents in host arithmetic. Elide the terminal multiplication by 1.
  for (Attribute extent : type.getShape())
    shape.push_back(expression(extent));
  for (size_t i = 0; i < type.getShape().size(); ++i) {
    json::Value stride = json::Array{"const", 1};
    bool first = true;
    for (size_t j = type.getShape().size(); j > i + 1; --j) {
      auto extent = expression(type.getShape()[j - 1]);
      if (first)
        stride = std::move(extent);
      else
        stride = json::Array{"mul", std::move(extent), std::move(stride)};
      first = false;
    }
    strides.push_back(std::move(stride));
  }
  return json::Object{{"shape", std::move(shape)},
                      {"strides", std::move(strides)},
                      {"offset", json::Array{"const", 0}},
                      {"dtype", descriptorDtype(type.getElementType())}};
}

std::string digest(StringRef bytes) {
  auto hash = llvm::SHA256::hash(llvm::ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size()));
  return llvm::toHex(hash, true);
}

//===----------------------------------------------------------------------===//
// Schema 2 (typed plans, C3): stages, fills and parameter declarations.
// Scalar bits are lowercase hex strings of the exact bit pattern (never
// decimal text), like the pad fills of the wire format itself.
//===----------------------------------------------------------------------===//

std::string hexBits(const llvm::APInt &bits) {
  return llvm::utohexstr(bits.getZExtValue(), /*LowerCase=*/true);
}

json::Value parameter(Attribute attr) {
  if (!attr)
    return nullptr;
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    json::Array shape, bits;
    for (int64_t extent : dense.getType().getShape())
      shape.push_back(extent);
    if (isa<FloatType>(dense.getElementType())) {
      for (const llvm::APFloat &value : dense.getValues<llvm::APFloat>())
        bits.push_back(hexBits(value.bitcastToAPInt()));
    } else {
      for (const llvm::APInt &value : dense.getValues<llvm::APInt>())
        bits.push_back(hexBits(value));
    }
    return json::Object{{"kind", "inline"},
                        {"dtype", descriptorDtype(dense.getElementType())},
                        {"shape", std::move(shape)},
                        {"bits", std::move(bits)}};
  }
  auto binding = cast<reloc::ParamBindingAttr>(attr);
  json::Array extents;
  for (Attribute extent : binding.getExtents())
    extents.push_back(expression(extent));
  return json::Object{{"kind", "binding"},
                      {"name", binding.getName()},
                      {"dtype", descriptorDtype(binding.getElementType())},
                      {"extents", std::move(extents)}};
}

// Channel maps are affine over logical result coordinates (["dim", i]) and
// plan symbols; their divisors may be symbolic, so floordiv/mod take two
// channel expressions (a vocabulary of its own, see docs/reloc-export.md).
std::optional<json::Value> channelExpression(AffineExpr expr,
                                             ArrayAttr symbols) {
  switch (expr.getKind()) {
  case AffineExprKind::Constant:
    return json::Array{"const", cast<AffineConstantExpr>(expr).getValue()};
  case AffineExprKind::DimId:
    return json::Array{
        "dim", static_cast<int64_t>(cast<AffineDimExpr>(expr).getPosition())};
  case AffineExprKind::SymbolId: {
    unsigned position = cast<AffineSymbolExpr>(expr).getPosition();
    if (position >= symbols.size())
      return std::nullopt;
    return json::Array{"symbol",
                       cast<StringAttr>(symbols[position]).getValue()};
  }
  case AffineExprKind::Add:
  case AffineExprKind::Mul:
  case AffineExprKind::FloorDiv:
  case AffineExprKind::Mod: {
    auto binary = cast<AffineBinaryOpExpr>(expr);
    auto lhs = channelExpression(binary.getLHS(), symbols);
    auto rhs = channelExpression(binary.getRHS(), symbols);
    if (!lhs || !rhs)
      return std::nullopt;
    const char *tag = expr.getKind() == AffineExprKind::Add        ? "add"
                      : expr.getKind() == AffineExprKind::Mul      ? "mul"
                      : expr.getKind() == AffineExprKind::FloorDiv ? "floordiv"
                                                                   : "mod";
    return json::Array{tag, std::move(*lhs), std::move(*rhs)};
  }
  case AffineExprKind::CeilDiv:
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<json::Value> stageJson(reloc::ValueStageAttr stage,
                                     ArrayAttr symbols) {
  json::Array shape;
  for (Attribute extent : stage.getShape())
    shape.push_back(expression(extent));
  json::Object out{
      {"transform", reloc::stringifyValueTransform(stage.getTransform())},
      {"policy", reloc::stringifyNumericPolicy(stage.getPolicy())},
      {"input_dtype", dtype(stage.getInputType())},
      {"output_dtype", dtype(stage.getOutputType())},
      {"shape", std::move(shape)},
      {"scale", parameter(stage.getScale())},
      {"zero_point", parameter(stage.getZeroPoint())},
      {"axis", stage.getAxis()},
      {"channel", nullptr}};
  if (AffineMap channel = stage.getChannel()) {
    if (channel.getNumResults() != 1)
      return std::nullopt;
    auto expr = channelExpression(channel.getResult(0), symbols);
    if (!expr)
      return std::nullopt;
    out["channel"] =
        json::Object{{"dims", static_cast<int64_t>(channel.getNumDims())},
                     {"expr", std::move(*expr)}};
  }
  return json::Value(std::move(out));
}

json::Value fillJson(reloc::TypedFillAttr fill) {
  llvm::APInt bits;
  if (auto value = dyn_cast<FloatAttr>(fill.getValue()))
    bits = value.getValue().bitcastToAPInt();
  else
    bits = cast<IntegerAttr>(fill.getValue()).getValue();
  return json::Object{{"dst_axis", fill.getDstAxis()},
                      {"stage", fill.getStage()},
                      {"dtype", dtype(fill.getValue().getType())},
                      {"bits", hexBits(bits)}};
}

// Runtime parameter declarations in first-declaration order, one per name
// (the plan verifier guarantees consistent redeclarations).
json::Array parameterDeclarations(reloc::TypedPlanAttr plan) {
  json::Array out;
  SmallVector<StringRef> seen;
  for (reloc::ValueStageAttr stage : plan.getStages()) {
    for (Attribute attr : {stage.getScale(), stage.getZeroPoint()}) {
      auto binding = dyn_cast_or_null<reloc::ParamBindingAttr>(attr);
      if (!binding || llvm::is_contained(seen, binding.getName()))
        continue;
      seen.push_back(binding.getName());
      json::Array extents;
      for (Attribute extent : binding.getExtents())
        extents.push_back(expression(extent));
      out.push_back(
          json::Object{{"name", binding.getName()},
                       {"dtype", descriptorDtype(binding.getElementType())},
                       {"extents", std::move(extents)}});
    }
  }
  return out;
}
// Validate the entire original region before folding. Block arguments can
// feed multiple chains, but intermediates and results have exactly one use.
int exportBacking(ModuleOp module, func::FuncOp function, Outputs &outputs,
                  StringRef inputHash, Operation *op,
                  llvm::function_ref<int(StringRef, StringRef)> unsupported) {
  bool repeat = isa<reloc::RepeatOp, reloc::RepeatInterleaveOp>(op);
  bool broadcast = repeat || isa<reloc::BroadcastOp>(op);
  auto ret = dyn_cast<func::ReturnOp>(function.front().getTerminator());
  if (!ret || function.getNumArguments() != 1 ||
      !llvm::hasSingleElement(function.front().without_terminator()) ||
      !llvm::equal(ret.getOperands(), op->getResults()) ||
      op->hasAttr("reloc.fallback"))
    return unsupported(repeat      ? "repeat_signature"
                       : broadcast ? "broadcast_signature"
                                   : "unbind_signature",
                       "expected ordered results of one packed input");
  StringRef badInput = repeat      ? "repeat_input"
                       : broadcast ? "broadcast_input"
                                   : "unbind_input";
  auto source =
      cast<sym::SymbolicTensorType>(function.getArgument(0).getType());
  auto element = source.getElementType();
  if (source.getShape().size() > 64 ||
      !(element.isF16() || element.isF32() || element.isBF16()))
    return unsupported(badInput, "expected a packed f16, bf16 or f32 input");

  PassManager passes(module.getContext());
  passes.addPass(reloc::createRelocFoldPass());
  if (failed(passes.run(module)) || failed(verify(module)))
    return 1;
  auto views = ret.getOperand(0).getDefiningOp<reloc::UnbindViewsOp>();
  auto copy = ret.getOperand(0).getDefiningOp<reloc::BroadcastCopyOp>();
  if (broadcast && (!copy || repeat != static_cast<bool>(copy.getTilesAttr())))
    return unsupported("broadcast_copy", "expected a dense broadcast copy");
  if (!broadcast &&
      (!views || !llvm::equal(ret.getOperands(), views.getOutputs())))
    return unsupported("unbind_views", "expected a complete unbind view plan");
  auto backing = (broadcast ? copy.getInput() : views.getInput())
                     .getDefiningOp<reloc::PlanResultOp>();
  if (!backing || backing.getInput() != function.getArgument(0))
    return unsupported(badInput, "expected one backing transfer");
  std::vector<std::string> names;
  auto encoded = reloc::encodePlan(backing.getPlan(), backing.getLoc(), &names);
  if (failed(encoded) || !names.empty())
    return 1;
  StringRef blob(reinterpret_cast<const char *>(encoded->data()),
                 encoded->size());
  auto array = [](ArrayRef<int64_t> values) {
    json::Array result;
    for (auto value : values)
      result.push_back(value);
    return result;
  };
  auto meta = baseManifest("ok", repeat ? 10 : broadcast ? 9 : 8, 0);
  meta["plan_count"] = 1;
  meta["symbols"] = json::Array{};
  meta["logical_source"] = descriptor(source);
  meta["logical_destination"] = descriptor(source);
  meta["constraints"] = json::Object{{"divisibility", json::Array{}}};
  if (broadcast) {
    json::Array shape;
    auto result = cast<sym::SymbolicTensorType>(copy.getResult().getType());
    for (auto extent : result.getShape())
      shape.push_back(cast<sym::ConstantExprAttr>(extent).getValue());
    json::Object mapping{{"shape", std::move(shape)},
                         {"reads", array(copy.getReads())},
                         {"writes", array(copy.getWrites())}};
    if (repeat)
      mapping["tiles"] = array(copy.getTilesAttr().asArrayRef());
    meta["broadcast"] = std::move(mapping);
  } else
    meta["views"] =
        json::Object{{"order", array(views.getOrder())},
                     {"axis", static_cast<int64_t>(views.getAxis())},
                     {"strides", array(views.getStrides())},
                     {"offsets", array(views.getOffsets())}};
  meta["plan_sha256"] = digest(blob);
  meta["input_sha256"] = inputHash;
  return outputs.publish(std::move(meta), blob) ? 0 : 1;
}

int exportWindows(ModuleOp module, func::FuncOp function, Outputs &outputs,
                  StringRef inputHash,
                  llvm::function_ref<int(StringRef, StringRef)> unsupported) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      !function.getNumArguments() || !function.getNumResults())
    return unsupported("window_signature",
                       "expected a nonempty single-block window region");
  if (isa<reloc::UnbindOp, reloc::BroadcastOp, reloc::RepeatOp,
          reloc::RepeatInterleaveOp>(function.front().front()))
    return exportBacking(module, function, outputs, inputHash,
                         &function.front().front(), unsupported);
  auto supported = [](Type t) {
    auto tensor = dyn_cast<sym::SymbolicTensorType>(t);
    return tensor && tensor.getShape().size() <= 64 &&
           (tensor.getElementType().isF32() ||
            tensor.getElementType().isF16()) &&
           reloc::staticElementCount(tensor).has_value();
  };
  for (auto arg : function.getArguments())
    if (!supported(arg.getType()) || arg.use_empty())
      return unsupported("window_input",
                         "expected live static f16/f32 input tensors");
  auto &block = function.front();
  auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
  if (!ret)
    return unsupported("window_signature", "expected func.return");
  Operation *root =
      ret.getNumOperands() == 1 ? ret.getOperand(0).getDefiningOp() : nullptr;
  bool stacked = isa_and_nonnull<reloc::StackOp>(root);
  bool concatenated = isa_and_nonnull<reloc::ConcatOp>(root);
  bool copies = isa_and_nonnull<reloc::CopyRegionsOp>(root);
  for (auto &op : block.without_terminator()) {
    if (auto split = dyn_cast<reloc::SplitOp>(op)) {
      if (!isa<BlockArgument>(split.getInput()) ||
          op.hasAttr("reloc.fallback") ||
          !llvm::equal(split.getOutputs(), ret.getOperands()) ||
          llvm::any_of(split.getOutputs(), [&](Value v) {
            return !v.hasOneUse() || !supported(v.getType());
          }))
        return unsupported("split_results",
                           "expected ordered independent split results");
      continue;
    }
    if (concatenated || copies) {
      if (&op != root)
        return unsupported(copies ? "copy_input" : "concat_input",
                           "expected dense placement arguments");
    } else if (stacked) {
      if (&op != root && !isa<reloc::PadOp>(op))
        return unsupported("stack_chain", "expected only pads before stack");
    } else if (!isa<reloc::WindowOp, reloc::TransposeOp, reloc::ReshapeOp,
                    reloc::PadOp, reloc::CastOp>(op))
      return unsupported(
          "window_operation",
          "expected original window, layout and cast operations");
    if (isa<reloc::CastOp>(op) && !typedPlans)
      return unsupported("typed_unsupported", "window casts require --typed");
    if (!supported(op.getResult(0).getType()) || op.hasAttr("reloc.fallback") ||
        !op.getResult(0).hasOneUse())
      return unsupported(
          "window_chain",
          "expected independent bounded chains without fallback markers");
  }
  PassManager passes(module.getContext());
  reloc::RelocFoldPassOptions options;
  options.canonicalize = !noCanonicalize;
  passes.addPass(reloc::createRelocFoldPass(options));
  if (failed(passes.run(module)) || failed(verify(module)))
    return 1;
  auto batch = stacked ? ret.getOperand(0).getDefiningOp<reloc::StackPlanOp>()
                       : reloc::StackPlanOp{};
  auto concat = concatenated
                    ? ret.getOperand(0).getDefiningOp<reloc::ConcatPlanOp>()
                    : reloc::ConcatPlanOp{};
  auto copy = copies ? ret.getOperand(0).getDefiningOp<reloc::CopyPlanOp>()
                     : reloc::CopyPlanOp{};
  if (copies && !copy)
    return unsupported("copy_input", "expected complete copy placement");
  if (concatenated && !concat)
    return unsupported("concat_input", "expected complete concat placement");
  if (stacked && !batch)
    return unsupported("stack_chain", "expected complete batch placement");
  for (Operation &op : block.without_terminator())
    if (!isa<reloc::WindowPlanResultOp, reloc::StackPlanOp, reloc::ConcatPlanOp,
             reloc::CopyPlanOp>(op)) {
      auto reason = op.getAttrOfType<StringAttr>("reloc.fallback_reason");
      return unsupported(reason ? reason.getValue() : StringRef("window_chain"),
                         "every result must fold to a complete window");
    }
  auto describe = [](Type t) {
    auto tensor = cast<sym::SymbolicTensorType>(t);
    json::Array dims;
    for (auto dim : tensor.getShape())
      dims.push_back(cast<sym::ConstantExprAttr>(dim).getValue());
    return json::Object{{"shape", std::move(dims)},
                        {"dtype", dtype(tensor.getElementType())}};
  };
  json::Array inputs, results;
  for (auto arg : function.getArguments())
    inputs.push_back(describe(arg.getType()));
  SmallVector<reloc::WindowPlanResultOp> plans;
  auto values = copy     ? copy.getInputs()
                : concat ? concat.getInputs()
                : batch  ? batch.getInputs()
                         : ret.getOperands();
  for (Value result : values) {
    auto op = result.getDefiningOp<reloc::WindowPlanResultOp>();
    if (!op || !isa<BlockArgument>(op.getInput()) || !result.hasOneUse())
      return unsupported("window_chain",
                         "each return must be a distinct window rooted at a "
                         "function argument");
    auto entry = describe(result.getType());
    entry["input"] =
        static_cast<int64_t>(cast<BlockArgument>(op.getInput()).getArgNumber());
    entry["base"] = op.getBase();
    entry["typed"] = isa<reloc::TypedPlanAttr>(op.getPlan());
    results.push_back(std::move(entry));
    plans.push_back(op);
  }
  auto encoded = reloc::encodeWindowPlans(function.getNumArguments(), plans,
                                          function.getLoc());
  if (failed(encoded))
    return 1;
  StringRef blob(reinterpret_cast<const char *>(encoded->data()),
                 encoded->size());
  auto meta = baseManifest("ok",
                           copies         ? 7
                           : concatenated ? 6
                           : stacked      ? 5
                                          : 4,
                           3);
  if (batch || concat || copy) {
    meta["batch"] = describe(ret.getOperand(0).getType());
    if (concat)
      meta["axis"] = static_cast<int64_t>(concat.getAxis());
    json::Array offsets;
    for (int64_t offset : copy     ? copy.getOffsets()
                          : concat ? concat.getOffsets()
                                   : batch.getOffsets())
      offsets.push_back(offset);
    meta["offsets"] = std::move(offsets);
  }
  meta["inputs"] = std::move(inputs);
  meta["results"] = std::move(results);
  meta["plan_count"] = static_cast<int64_t>(plans.size());
  meta["plan_sha256"] = digest(blob);
  meta["input_sha256"] = inputHash;
  return outputs.publish(std::move(meta), blob) ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
  if (!llvm::cl::ParseCommandLineOptions(argc, argv, "Layout plan exporter\n",
                                         &llvm::errs()))
    return 1;
  Outputs outputs;
  if (!outputs.preflight())
    return 1;
  auto unsupported = [&](StringRef reason, StringRef detail) {
    auto meta = baseManifest("unsupported");
    meta["reason"] = reason;
    meta["detail"] = detail;
    return outputs.publish(std::move(meta)) ? 2 : 1;
  };
  auto buffer = llvm::MemoryBuffer::getFile(input);
  if (!buffer) {
    llvm::errs() << "cannot read " << input << ": "
                 << buffer.getError().message() << '\n';
    return 1;
  }
  std::string inputHash = digest((*buffer)->getBuffer());
  DialectRegistry registry;
  registry.insert<sym::SymDialect, reloc::RelocDialect, func::FuncDialect,
                  arith::ArithDialect>();
  MLIRContext context(registry);
  context.allowUnregisteredDialects();
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*buffer), llvm::SMLoc());
  auto module = parseSourceFile<ModuleOp>(sourceMgr, &context);
  if (!module || failed(verify(*module)))
    return 1;
  SmallVector<func::FuncOp> functions;
  for (Operation &op : module->getBody()->getOperations()) {
    if (auto function = dyn_cast<func::FuncOp>(op))
      functions.push_back(function);
    else
      return unsupported("unsupported_operation",
                         "module may contain only one function");
  }
  if (functions.size() != 1)
    return unsupported("invalid_function_count",
                       "expected exactly one function");
  func::FuncOp function = functions.front();
  if (auto contract =
          function->getAttrOfType<reloc::ContractAttr>("reloc.contract");
      contract && !contract.hasImplicitLayoutsAndNoGuards())
    return unsupported(
        "binding_contract",
        "wire formats require implicit dense layouts and no additional guards");
  auto storage = function->getAttrOfType<StringAttr>("reloc.storage_dtype");
  if (storage && windowPlans)
    return unsupported("storage_transform_unsupported",
                       "byte storage requires a layout-only chain");
  if (windowPlans)
    return exportWindows(*module, function, outputs, inputHash, unsupported);
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      (function.getNumArguments() != 1 && function.getNumArguments() != 2) ||
      function.getNumResults() != 1)
    return unsupported(
        "unsupported_signature",
        "expected one block, one result, and one source with optional indices");
  if (asyncH2DPlans) {
    auto &block = function.front();
    auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
    auto upload = dyn_cast<reloc::AsyncH2DOp>(block.front());
    if (!upload || !ret ||
        !llvm::hasSingleElement(block.without_terminator()) ||
        function.getNumArguments() != 1 ||
        upload.getInput() != function.getArgument(0) ||
        ret.getOperand(0) != upload.getResult() || storage ||
        function.getArgAttr(0, "reloc.shape_input") ||
        upload->hasAttr("reloc.fallback"))
      return unsupported("async_h2d_signature",
                         "expected a single direct upload");
    PassManager passes(&context);
    passes.addPass(reloc::createRelocFoldPass());
    if (failed(passes.run(*module)) || failed(verify(*module)))
      return 1;
    auto plan = ret.getOperand(0).getDefiningOp<reloc::AsyncH2DPlanOp>();
    if (!plan || !llvm::hasSingleElement(block.without_terminator()))
      return unsupported("async_h2d_chain",
                         "expected a verified pinned upload plan");
    auto encoded = reloc::encodeAsyncH2DPlan(plan);
    if (encoded.empty())
      return 1;
    StringRef blob(reinterpret_cast<const char *>(encoded.data()),
                   encoded.size());
    auto meta = baseManifest("ok", 13, 6);
    auto src = cast<sym::SymbolicTensorType>(plan.getInput().getType());
    json::Array shape;
    for (auto dim : src.getShape())
      shape.push_back(cast<sym::ConstantExprAttr>(dim).getValue());
    meta["plan_count"] = 1;
    meta["shape"] = std::move(shape);
    auto type = src.getElementType();
    meta["dtype"] = type.isF16()    ? "float16"
                    : type.isBF16() ? "bfloat16"
                    : type.isF32()  ? "float32"
                                    : "int8";
    meta["bytes"] = plan.getBytesAttr().getInt();
    meta["pinned"] = true;
    meta["current_stream"] = true;
    meta["retain_until_complete"] = true;
    meta["input_sha256"] = inputHash;
    meta["plan_sha256"] = digest(blob);
    return outputs.publish(std::move(meta), blob) ? 0 : 1;
  }
  if (d2hPlans) {
    if (function.getNumArguments() != 1)
      return unsupported("d2h_signature", "expected one CUDA input");
    auto &block = function.front();
    auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
    Value previous = function.getArgument(0);
    for (Operation &op : block.without_terminator()) {
      if (!isa<reloc::D2HOp, reloc::CastOp, reloc::ClampUnitOp, reloc::ScaleOp,
               reloc::RoundEvenOp, reloc::ToUInt8Op>(op) ||
          op.getOperand(0) != previous || !previous.hasOneUse())
        return unsupported("d2h_chain", "expected a single original D2H chain");
      previous = op.getResult(0);
    }
    if (!ret || ret.getOperand(0) != previous)
      return unsupported("d2h_chain",
                         "expected the complete conversion result");
    PassManager passes(&context);
    passes.addPass(reloc::createRelocFoldPass());
    if (failed(passes.run(*module)) || failed(verify(*module)))
      return 1;
    auto plan = ret.getOperand(0).getDefiningOp<reloc::D2HPlanOp>();
    if (!plan || !llvm::hasSingleElement(block.without_terminator()))
      return unsupported("d2h_chain",
                         "expected a verified D2H conversion plan");
    auto encoded = reloc::encodeD2HPlan(plan);
    StringRef blob(reinterpret_cast<const char *>(encoded.data()),
                   encoded.size());
    auto meta = baseManifest("ok", 12, 5);
    meta["plan_count"] = 1;
    json::Array shape;
    for (auto dim :
         cast<sym::SymbolicTensorType>(plan.getInput().getType()).getShape())
      shape.push_back(cast<sym::ConstantExprAttr>(dim).getValue());
    meta["shape"] = std::move(shape);
    meta["stages"] = json::Array{"widen_f32", "clamp_unit", "scale",
                                 "round_even", "to_uint8"};
    meta["scale"] = plan.getFactorAttr().getInt();
    meta["original_cut"] = plan.getOriginalAttr().getInt();
    meta["cuts"] = json::Array(plan.getCuts());
    meta["input_sha256"] = inputHash;
    meta["plan_sha256"] = digest(blob);
    return outputs.publish(std::move(meta), blob) ? 0 : 1;
  }
  if (maskedFillPlans) {
    auto &block = function.front();
    auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
    auto fill = dyn_cast<reloc::MaskedFillOp>(block.front());
    if (!fill || !ret || !llvm::hasSingleElement(block.without_terminator()) ||
        function.getNumArguments() != 2 ||
        ret.getOperand(0) != fill.getResult() ||
        fill.getInput() != function.getArgument(0) ||
        fill.getMask() != function.getArgument(1) ||
        function.getArgAttr(1, "reloc.shape_input") ||
        fill->hasAttr("reloc.fallback"))
      return unsupported("masked_fill_signature",
                         "expected one host masked fill of the two arguments");
    PassManager passes(&context);
    passes.addPass(reloc::createRelocFoldPass());
    if (failed(passes.run(*module)) || failed(verify(*module)))
      return 1;
    auto plan = ret.getOperand(0).getDefiningOp<reloc::MaskedFillPlanOp>();
    if (!plan)
      return unsupported("masked_fill_chain",
                         "expected a complete masked fill plan");
    auto encoded = reloc::encodeMaskedFillPlan(plan);
    StringRef blob(reinterpret_cast<const char *>(encoded.data()),
                   encoded.size());
    auto shape = [](Value value) {
      json::Array result;
      for (auto dim : cast<sym::SymbolicTensorType>(value.getType()).getShape())
        result.push_back(cast<sym::ConstantExprAttr>(dim).getValue());
      return result;
    };
    auto meta = baseManifest("ok", 11, 4);
    meta["plan_count"] = 1;
    meta["shape"] = shape(plan.getInput());
    meta["dtype"] = cast<sym::SymbolicTensorType>(plan.getInput().getType())
                            .getElementType()
                            .isF16()
                        ? "float16"
                        : "float32";
    meta["mask_shape"] = shape(plan.getMask());
    meta["mask_device"] = "cpu";
    meta["mask_dtype"] = "bool";
    meta["mask_strides"] = json::Array(plan.getReads());
    meta["fill_bits"] = plan.getBitsAttr().getInt();
    meta["input_sha256"] = inputHash;
    meta["plan_sha256"] = digest(blob);
    return outputs.publish(std::move(meta), blob) ? 0 : 1;
  }

  // A shape-only operand witnesses named sizes in the binding contract.
  // It has no payload and must never be consumed as an index or data tensor.
  bool shapeInput = function.getNumArguments() == 2 &&
                    function.getArgAttrOfType<UnitAttr>(1, "reloc.shape_input");
  SmallVector<StringRef> sizeNames;
  if (shapeInput) {
    auto sizes =
        dyn_cast<sym::SymbolicTensorType>(function.getArgument(1).getType());
    if (!sizes || !sizes.getElementType().isInteger(64) ||
        sizes.getShape().empty() ||
        !llvm::all_of(sizes.getShape(),
                      [](Attribute extent) {
                        return isa<sym::SymbolExprAttr>(extent);
                      }) ||
        !function.getArgument(1).use_empty() ||
        !function->getAttrOfType<reloc::ContractAttr>("reloc.contract"))
      return unsupported(
          "unsupported_signature",
          "expected unused contracted shape input with named dimensions");
    for (Attribute dim : sizes.getShape()) {
      StringRef name = cast<sym::SymbolExprAttr>(dim).getName();
      if (llvm::is_contained(sizeNames, name))
        return unsupported("unsupported_signature", "duplicate shape input");
      sizeNames.push_back(name);
    }
  }
  bool indexedSignature = function.getNumArguments() == 2 && !shapeInput;
  if (indexedSignature && !indexedPlans)
    return unsupported("indexed_unsupported",
                       "index selection needs --indexed");
  auto source =
      dyn_cast<sym::SymbolicTensorType>(function.getArgument(0).getType());
  auto destination =
      dyn_cast<sym::SymbolicTensorType>(function.getResultTypes()[0]);
  if (!source || !destination)
    return unsupported("unsupported_signature",
                       "input and result must be symbolic tensors");
  for (Attribute dim : source.getShape())
    if (auto symbol = dyn_cast<sym::SymbolExprAttr>(dim);
        symbol && llvm::is_contained(sizeNames, symbol.getName()))
      return unsupported("unsupported_signature",
                         "shape input repeats a source dimension");
  // Validate every intermediate too, before PlanBuilder can assert on rank 0.
  auto validateType = [&](Type type) -> StringRef {
    auto tensor = dyn_cast<sym::SymbolicTensorType>(type);
    if (!tensor || tensor.getShape().empty())
      return "unsupported_descriptor";
    if (descriptorDtype(tensor.getElementType()).empty())
      return "unsupported_dtype";
    for (Attribute extent : tensor.getShape()) {
      if (!supportedExpr(extent))
        return "unsupported_expression";
      if (auto c = dyn_cast<sym::ConstantExprAttr>(extent);
          c && c.getValue() <= 0)
        return "unsupported_descriptor";
    }
    return {};
  };
  for (Type type : {Type(source), Type(destination)})
    if (auto reason = validateType(type); !reason.empty())
      return unsupported(reason, "requires positive rank, positive static "
                                 "extents and supported dtype/expressions");
  Value previous = function.getArgument(0);
  size_t chainCount = 0;
  bool typedChain = false;
  bool indexedChain = false;
  bool storageOnly = storage || source.getElementType().isSignlessInteger(32) ||
                     source.getElementType().isSignlessInteger(64);
  auto &block = function.front();
  for (Operation &op : block.without_terminator()) {
    if (isa<reloc::PlanResultOp, reloc::TypedPlanResultOp,
            reloc::IndexedPlanResultOp, reloc::WindowPlanResultOp>(op))
      return unsupported("prefolded_input",
                         "input must contain original reloc chain operations");
    if (storageOnly && !isa<reloc::TransposeOp, reloc::ReshapeOp>(op))
      return unsupported(
          "storage_transform_unsupported",
          "integer and boolean storage supports only transpose and reshape");
    if (isa<reloc::WindowOp>(op))
      return unsupported("window_unsupported",
                         "wire v0-v2 cannot encode a window base");
    if (isa<reloc::IndexSelectOp, reloc::GatherOp, reloc::TakeAlongDimOp,
            reloc::EmbeddingOp>(op)) {
      Value index = op.getOperand(1);
      if (!indexedSignature || chainCount != 0 ||
          index != function.getArgument(1) || !index.hasOneUse())
        return unsupported(
            "indexed_chain_unsupported",
            "selection must consume the second argument at the chain root");
      auto indices = cast<sym::SymbolicTensorType>(index.getType());
      for (Attribute extent : indices.getShape())
        if (!supportedExpr(extent))
          return unsupported("unsupported_expression",
                             "unsupported index shape expression");
      indexedChain = true;
    }
    // C1 defines the typed value transforms; C2 folds them into
    // #reloc.typed_plan; C3 encodes that as wire format v1 behind --typed.
    // The layout-only interface (schema 1, wire v0) never encodes them.
    if (reloc::isTypedValueTransformOp(&op)) {
      if (!typedPlans)
        return unsupported("typed_unsupported",
                           "typed value transforms (reloc.cast, "
                           "reloc.quantize, reloc.dequantize) need --typed; "
                           "the layout-only interface (schema 1, wire format "
                           "v0) never encodes them");
      typedChain = true;
      // Binding extents enter the manifest and the wire: same vocabulary.
      for (NamedAttribute attr : op.getAttrs())
        if (auto binding = dyn_cast<reloc::ParamBindingAttr>(attr.getValue()))
          for (Attribute extent : binding.getExtents())
            if (!supportedExpr(extent))
              return unsupported("unsupported_expression",
                                 "parameter binding extents need supported "
                                 "expressions");
    }
    if (!reloc::isFoldableChainOp(&op))
      return unsupported(
          "unsupported_operation",
          "function contains an operation outside the layout chain");
    if (op.hasAttr("reloc.fallback"))
      return unsupported("fold_unsupported", "chain has a fallback marker");
    if (op.getOperand(0) != previous || !previous.hasOneUse())
      return unsupported(
          "disconnected_chain",
          "every chain value must have exactly its next chain use");
    if (auto reason = validateType(op.getResult(0).getType()); !reason.empty())
      return unsupported(reason, "unsupported intermediate tensor descriptor");
    if (auto pad = dyn_cast<reloc::PadOp>(op))
      if (!supportedExpr(pad.getLo()) || !supportedExpr(pad.getHi()))
        return unsupported("unsupported_expression",
                           "pad widths need supported expressions");
    previous = op.getResult(0);
    ++chainCount;
  }
  if (!chainCount)
    return unsupported("empty_chain", "expected at least one reloc operation");
  if (indexedSignature != indexedChain)
    return unsupported("unsupported_signature",
                       "second argument must be the index operand");
  auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
  if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != previous ||
      !previous.hasOneUse())
    return unsupported("disconnected_chain",
                       "return must consume exactly the final chain result");
  auto logicalSource = descriptor(source);
  auto logicalDestination = descriptor(destination);
  if (storage) {
    logicalSource["dtype"] = storage.getValue();
    logicalDestination["dtype"] = storage.getValue();
  }
  PassManager passes(&context);
  reloc::RelocFoldPassOptions foldOptions;
  foldOptions.canonicalize = !noCanonicalize;
  passes.addPass(reloc::createRelocFoldPass(foldOptions));
  if (failed(passes.run(*module)) || failed(verify(*module)))
    return 1;
  reloc::PlanResultOp result;
  reloc::TypedPlanResultOp typedResult;
  reloc::IndexedPlanResultOp indexedResult;
  size_t planCount = 0;
  bool residual = false;
  module->walk([&](Operation *op) {
    if (auto plan = dyn_cast<reloc::IndexedPlanResultOp>(op)) {
      indexedResult = plan;
      ++planCount;
    } else if (auto plan = dyn_cast<reloc::PlanResultOp>(op)) {
      result = plan;
      ++planCount;
    } else if (auto plan = dyn_cast<reloc::TypedPlanResultOp>(op)) {
      // A typed plan (C2) is never a v0 artifact: without --typed it is a
      // residual, never a success.
      if (typedPlans) {
        typedResult = plan;
        ++planCount;
      } else {
        residual = true;
      }
    }
    if (op->hasAttr("reloc.fallback") || reloc::isFoldableChainOp(op))
      residual = true;
  });
  if (indexedChain) {
    if (residual || planCount != 1 || !indexedResult)
      return unsupported(
          "fold_unsupported",
          "index selection did not fold to one complete indexed plan");
    auto plan = indexedResult.getPlan();
    std::vector<std::string> names;
    auto encoded =
        reloc::encodeIndexedPlan(plan, indexedResult.getLoc(), &names);
    if (failed(encoded))
      return 1;
    StringRef blob(reinterpret_cast<const char *>(encoded->data()),
                   encoded->size());
    json::Array symbols;
    for (const auto &name : names)
      symbols.push_back(name);
    auto meta = baseManifest("ok", 3, 2);
    meta["plan_count"] = 1;
    meta["symbols"] = std::move(symbols);
    meta["logical_source"] = std::move(logicalSource);
    meta["logical_destination"] = std::move(logicalDestination);
    auto axis = plan.getTakeAlongAxis() ? plan.getTakeAlongAxis()
                                        : plan.getGatherAxis();
    const char *selection = plan.getEmbeddingAxis()   ? "embedding"
                            : plan.getTakeAlongAxis() ? "take_along_dim"
                            : plan.getGatherAxis()    ? "gather"
                                                      : "index_select";
    meta[selection] =
        json::Object{{"axis", axis ? axis.getInt() : 0},
                     {"policy", plan.getPolicy()},
                     {"indices", descriptor(cast<sym::SymbolicTensorType>(
                                     function.getArgument(1).getType()))}};
    meta["constraints"] = json::Object{{"divisibility", json::Array{}}};
    meta["plan_sha256"] = digest(blob);
    meta["input_sha256"] = inputHash;
    return outputs.publish(std::move(meta), blob) ? 0 : 1;
  }
  if (residual || planCount != 1 || (typedResult != nullptr) != typedChain)
    return unsupported("fold_unsupported",
                       "reloc-fold did not produce exactly one complete plan");
  reloc::PlanAttr layout =
      typedResult ? typedResult.getPlan().getLayout() : result.getPlan();
  json::Array divisibility;
  for (auto constraint : layout.getDivisibility()) {
    if (!supportedExpr(constraint.getExpr()) || constraint.getDivisor() <= 0)
      return unsupported("unsupported_expression",
                         "compiler constraint is outside manifest vocabulary");
    divisibility.push_back(
        json::Object{{"expr", expression(constraint.getExpr())},
                     {"divisor", constraint.getDivisor()}});
  }
  json::Array stages, fills;
  if (typedResult) {
    reloc::TypedPlanAttr plan = typedResult.getPlan();
    for (reloc::ValueStageAttr stage : plan.getStages()) {
      auto entry = stageJson(stage, plan.getSymbols());
      if (!entry)
        return unsupported("unsupported_expression",
                           "channel map is outside manifest vocabulary");
      stages.push_back(std::move(*entry));
    }
    for (reloc::TypedFillAttr fill : plan.getFills())
      fills.push_back(fillJson(fill));
  }
  std::vector<std::string> symbolNames;
  FailureOr<std::vector<uint8_t>> encoded =
      typedResult
          ? reloc::encodeTypedPlan(typedResult.getPlan(), typedResult.getLoc(),
                                   &symbolNames)
          : reloc::encodePlan(result.getPlan(), result.getLoc(), &symbolNames);
  if (failed(encoded))
    return 1;
  StringRef blob(reinterpret_cast<const char *>(encoded->data()),
                 encoded->size());
  json::Array symbols;
  for (const auto &name : symbolNames)
    symbols.push_back(name);
  auto meta = typedResult ? baseManifest("ok", 2, 1) : baseManifest("ok");
  if (shapeInput) {
    json::Array sizeInputs;
    for (StringRef name : sizeNames) {
      if (!llvm::is_contained(symbolNames, name))
        return unsupported("unsupported_signature", "unused shape input");
      sizeInputs.push_back(name);
    }
    meta["size_inputs"] = std::move(sizeInputs);
  }
  meta["plan_count"] = 1;
  meta["symbols"] = std::move(symbols);
  meta["logical_source"] = std::move(logicalSource);
  meta["logical_destination"] = std::move(logicalDestination);
  meta["constraints"] = json::Object{{"divisibility", std::move(divisibility)}};
  if (typedResult) {
    meta["stages"] = std::move(stages);
    meta["fills"] = std::move(fills);
    meta["parameters"] = parameterDeclarations(typedResult.getPlan());
  }
  meta["plan_sha256"] = digest(blob);
  meta["input_sha256"] = inputHash;
  return outputs.publish(std::move(meta), blob) ? 0 : 1;
}
