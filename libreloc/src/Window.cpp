//===- Window.cpp - Checked displacement and dense host execution ---------===//
#include "reloc/Window.h"
#include "reloc/Execute.h"
#include "reloc/TypedValue.h"

namespace reloc {
namespace {
std::optional<int64_t> constant(const ExprStream &expr) {
  if (expr.size() != 1 || expr.front().op != ExprOp::PushConst)
    return std::nullopt;
  return expr.front().value;
}

bool footprint(WindowTensor &tensor) {
  int64_t bytes = tensor.width;
  for (auto extent : tensor.shape)
    if (extent <= 0 || __builtin_mul_overflow(bytes, extent, &bytes))
      return false;
  tensor.bytes = bytes;
  return true;
}

bool dense(const TensorDesc &desc, WindowTensor &out) {
  if (desc.extents.empty() || desc.extents.size() > 64 ||
      !desc.strides.empty() || constant(desc.offset) != 0 ||
      desc.elementType.kind != ElementTypeKind::Float ||
      (desc.elementType.bitwidth != 16 && desc.elementType.bitwidth != 32))
    return false;
  out.width = typed::byteWidth(desc.elementType);
  for (const auto &dim : desc.extents)
    out.shape.push_back(constant(dim).value_or(0));
  return footprint(out);
}

// Recheck the compiler's read span against the physical source. The logical
// output may have more dimensions than the coalesced plan.
bool validMap(const RelocationPlan &layout, const WindowResult &result,
              const WindowTensor &source, const WindowTensor &dst) {
  if (layout.axes.size() != dst.shape.size() || layout.noCopy ||
      !layout.symbols.empty() || dst.bytes != result.tensor.bytes ||
      (dst.shape.size() == result.tensor.shape.size() &&
       dst.shape != result.tensor.shape))
    return false;
  std::vector<int64_t> widths(dst.shape.size(), -1);
  for (const auto &pad : layout.padFill) {
    auto lo = constant(pad.lo), hi = constant(pad.hi);
    if (pad.dstAxis >= widths.size() || widths[pad.dstAxis] != -1 || !lo ||
        !hi || *lo < 0 || *hi < 0 ||
        !typed::sameType(pad.fillType, layout.dst.elementType) ||
        pad.fillBits != layout.padFill.front().fillBits ||
        __builtin_add_overflow(*lo, *hi, &widths[pad.dstAxis]))
      return false;
  }
  int64_t last = result.base, writes = 1;
  for (size_t i = layout.axes.size(); i-- > 0;) {
    const auto &axis = layout.axes[i];
    auto extent = constant(axis.extent), stride = constant(axis.srcStride);
    int64_t span;
    if (!extent || *extent <= 0 || !stride || *stride <= 0 ||
        *extent != dst.shape[i] - (widths[i] < 0 ? 0 : widths[i]) ||
        constant(axis.dstStride) != writes ||
        __builtin_mul_overflow(*extent - 1, *stride, &span) ||
        __builtin_add_overflow(last, span, &last))
      return false;
    writes *= dst.shape[i]; // dense() already checked the product.
  }
  return last < source.bytes / source.width;
}

bool validBuffer(const void *ptr, size_t bytes, const WindowTensor &tensor) {
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  return ptr && bytes == static_cast<uint64_t>(tensor.bytes) &&
         address % tensor.width == 0 && bytes <= UINTPTR_MAX - address;
}

bool overlaps(WindowProgram::Output a, const void *data, size_t size) {
  auto start = reinterpret_cast<uintptr_t>(a.data);
  auto other = reinterpret_cast<uintptr_t>(data);
  return start < other + size && other < start + a.bytes;
}
} // namespace

std::optional<std::string>
WindowProgram::append(WindowResult result, const RelocationPlan &layout,
                      const TypedRelocationPlan *typedPlan) {
  WindowTensor source, dst;
  if (!dense(layout.src, source) || !dense(layout.dst, dst))
    return "expected static dense f16/f32 window endpoints";
  result.tensor.width = dst.width;
  if (!footprint(result.tensor) || !validMap(layout, result, source, dst))
    return "window does not prove bounded reads and dense disjoint writes";
  auto &existing = sources[result.input];
  if (existing.width &&
      (existing.width != source.width || existing.shape != source.shape))
    return "inconsistent shared window source";
  existing = source;
  if (typedPlan) {
    for (const auto &stage : typedPlan->stages)
      if (stage.transform != ValueTransformKind::Cast)
        return "window host execution supports casts only";
    auto binding = bindTyped(*typedPlan, {}, {});
    if (auto *error = std::get_if<BindError>(&binding))
      return error->message;
    auto &bound = std::get<TypedBoundPlan>(binding);
    if (bound.sourceExtents != source.shape ||
        bound.resultExtents != result.tensor.shape)
      return "inconsistent typed window descriptors";
    auto program = typed::prepareProgram(bound);
    if (auto *error = std::get_if<typed::ExecutionError>(&program))
      return error->message;
    programs.emplace_back(std::get<typed::Program>(std::move(program)));
  } else {
    if (source.width != dst.width)
      return "layout window changes element type";
    auto binding = reloc::bind(layout, {});
    if (auto *error = std::get_if<BindError>(&binding))
      return error->message;
    programs.emplace_back(std::get<BoundPlan>(std::move(binding)));
  }
  destinations.push_back(std::move(result));
  return std::nullopt;
}

std::variant<std::vector<BoundPlan>, BindError>
WindowProgram::stackLayouts(const std::vector<int64_t> &offsets) const {
  if (offsets.empty() || offsets.size() != destinations.size() ||
      offsets.size() != sources.size())
    return BindError{"expected one offset per stack input"};
  const auto &slot = destinations.front().tensor;
  std::vector<BoundPlan> layouts;
  int64_t next = 0;
  for (size_t i = 0; i < offsets.size(); ++i) {
    const auto &result = destinations[i];
    auto *layout = std::get_if<BoundPlan>(&programs[i]);
    if (!layout || result.input != i || result.base != 0 ||
        result.tensor.shape != slot.shape ||
        result.tensor.width != slot.width || offsets[i] != next ||
        layout->totalBytes != slot.bytes || next > INT64_MAX - slot.bytes)
      return BindError{"invalid stack layout or byte offset"};
    next += slot.bytes;
    layouts.push_back(*layout);
  }
  return layouts;
}

const BoundPlan *WindowProgram::transferLayout() const {
  if (programs.size() != 1 || sources.size() != 1)
    return nullptr;
  auto *layout = std::get_if<BoundPlan>(&programs.front());
  return layout && layout->padRegions.empty() ? layout : nullptr;
}

std::variant<BufferView, BindError>
WindowProgram::bindSource(BufferView source) const {
  auto *layout = transferLayout();
  if (!layout)
    return BindError{"expected one layout-only window without padding"};
  const auto &input = sources.front();
  if (source.kind != MemoryKind::Host || source.extents != input.shape ||
      source.elementSize != input.width || source.offsetBytes != 0)
    return BindError{"window source descriptor mismatch"};
  auto span = viewSpanBytes(source, "window input");
  if (auto *error = std::get_if<TransferError>(&span))
    return BindError{error->message};
  int64_t stride = 1;
  for (size_t i = input.shape.size(); i-- > 0;) {
    if (source.strides[i] != stride)
      return BindError{"window requires dense source strides"};
    stride *= input.shape[i]; // checked by dense() at decode
  }
  // validMap proves base and every addressed element lie inside this input.
  // Keep the original allocation and capacity for the transport validator.
  source.offsetBytes = destinations.front().base * input.width;
  source.extents = layout->extents;
  source.strides = layout->srcStrides;
  auto checked =
      validateTransferSource(*layout, source, TransferDirection::HostToDevice);
  if (auto *error = std::get_if<TransferError>(&checked))
    return BindError{error->message};
  return source;
}

std::optional<std::string>
WindowProgram::execute(const std::vector<Input> &inputs,
                       const std::vector<Output> &outputs) const {
  if (inputs.size() != sources.size() || outputs.size() != destinations.size())
    return "window buffer count mismatch";
  for (size_t i = 0; i < inputs.size(); ++i)
    if (!validBuffer(inputs[i].data, inputs[i].bytes, sources[i]))
      return "window input size or alignment mismatch";
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto out = outputs[i];
    if (!validBuffer(out.data, out.bytes, destinations[i].tensor))
      return "window output size or alignment mismatch";
    for (auto in : inputs)
      if (overlaps(out, in.data, in.bytes))
        return "window output overlaps input";
    for (size_t j = 0; j < i; ++j)
      if (overlaps(out, outputs[j].data, outputs[j].bytes))
        return "window outputs overlap";
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &entry = destinations[i];
    auto src = static_cast<const uint8_t *>(inputs[entry.input].data) +
               entry.base * sources[entry.input].width;
    if (auto *bound = std::get_if<BoundPlan>(&programs[i])) {
      executeH2D(*bound, src, outputs[i].data);
    } else {
      const auto &program = std::get<typed::Program>(programs[i]);
      if (auto error = typed::executeHost(program, 0, program.stages.size(),
                                          src, outputs[i].data))
        return error->message;
    }
  }
  return std::nullopt;
}
} // namespace reloc
