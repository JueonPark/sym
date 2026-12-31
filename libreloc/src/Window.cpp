//===- Window.cpp - Checked displacement and dense host execution ---------===//
#include "reloc/Window.h"
#include "reloc/Execute.h"
#include "reloc/TypedValue.h"
#include <cstring>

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

// Match the actual bound map, including the coalescing of adjacent
// unpadded axes. Shape agreement alone cannot prove the placement.
bool topLeftImage(const BoundPlan &plan, const WindowTensor &src,
                  const WindowTensor &slot) {
  if (src.shape.size() != 3 || src.shape[0] != slot.shape[0])
    return false;
  int64_t read = src.bytes / src.width, write = slot.bytes / slot.width;
  int64_t extent = 1;
  size_t axis = 0, pad = 0;
  for (size_t i = 0; i < 3; ++i) {
    read /= src.shape[i];
    write /= slot.shape[i];
    extent *= src.shape[i]; // footprint() checked both dense products.
    int64_t extra = slot.shape[i] - src.shape[i];
    if (extra) {
      if (extra < 0 || pad >= plan.padRegions.size())
        return false;
      const auto &region = plan.padRegions[pad++];
      if (region.axis != axis || region.lo || region.hi != extra ||
          region.fillBits)
        return false;
    } else if (i + 1 < 3 && src.shape[i + 1] == slot.shape[i + 1]) {
      continue;
    }
    if (axis >= plan.extents.size() || plan.extents[axis] != extent ||
        plan.srcStrides[axis] != read || plan.dstStrides[axis] != write)
      return false;
    ++axis;
    extent = 1;
  }
  return axis == plan.extents.size() && pad == plan.padRegions.size();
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

bool WindowProgram::identityMap(size_t i) const {
  const auto &src = sources[i];
  const auto &dst = destinations[i];
  auto *map = std::get_if<BoundPlan>(&programs[i]);
  return map && dst.input == i && !dst.base && dst.tensor.shape == src.shape &&
         map->padRegions.empty() && map->extents.size() == 1 &&
         map->srcStrides[0] == 1 && map->dstStrides[0] == 1 &&
         map->totalBytes == src.bytes;
}

std::variant<PlacementLayout, BindError>
WindowProgram::bindCopies(const std::vector<int64_t> &offsets) const {
  if (offsets.empty() || offsets.size() + 1 != sources.size() ||
      sources.size() != destinations.size() || !identityMap(0) ||
      sources.front().shape.size() < 2)
    return BindError{"invalid copy destination or input count"};
  PlacementLayout result;
  result.destination = sources.front();
  const auto &dst = result.destination;
  result.rowPitch = dst.shape.back() * dst.width;
  result.rowCount = dst.shape[dst.shape.size() - 2];
  int64_t planePitch = result.rowPitch * result.rowCount;
  int64_t planes = dst.bytes / planePitch;
  for (size_t i = 0; i < offsets.size(); ++i) {
    const auto &src = sources[i + 1];
    int64_t offset = offsets[i];
    if (!identityMap(i + 1) || src.width != dst.width || src.shape.size() < 2 ||
        src.shape.size() > dst.shape.size() || offset < 0 || offset % dst.width)
      return BindError{"invalid copy source or byte offset"};
    int64_t width = src.shape.back() * src.width;
    int64_t rows = src.shape[src.shape.size() - 2];
    int64_t depth = src.bytes / width / rows;
    int64_t plane = offset / planePitch;
    int64_t y = offset % planePitch / result.rowPitch;
    int64_t x = offset % result.rowPitch;
    if (plane > planes - depth || y > result.rowCount - rows ||
        x > result.rowPitch - width)
      return BindError{"copy rectangle outside destination"};
    for (size_t j = 0; j < i; ++j) {
      const auto &other = result.regions[j];
      int64_t p = offsets[j] / planePitch;
      int64_t r = offsets[j] % planePitch / result.rowPitch;
      int64_t c = offsets[j] % result.rowPitch;
      if (plane < p + other.planes && p < plane + depth && y < r + other.rows &&
          r < y + rows && x < c + other.width && c < x + width)
        return BindError{"copy rectangles overlap"};
    }
    result.regions.push_back({depth, rows, width});
    result.sources.push_back(src);
  }
  result.prefixes = offsets;
  return result;
}

std::variant<ConcatLayout, BindError>
WindowProgram::bindConcat(int64_t axis,
                          const std::vector<int64_t> &offsets) const {
  if (offsets.size() < 2 || offsets.size() != sources.size() ||
      offsets.size() != destinations.size() || axis < 0 ||
      static_cast<size_t>(axis) >= sources.front().shape.size())
    return BindError{"invalid concat axis or input count"};
  ConcatLayout result;
  result.sources = sources;
  result.destination = sources.front();
  auto &shape = result.destination.shape;
  for (int64_t k = 0; k < axis; ++k)
    result.rowCount *= shape[k]; // bounded by the checked first input
  shape[axis] = 0;
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto &src = sources[i];
    if (!identityMap(i) || src.width != result.destination.width ||
        src.shape.size() != shape.size())
      return BindError{"concat requires ordered identity maps"};
    for (size_t k = 0; k < shape.size(); ++k)
      if (k != static_cast<size_t>(axis) && shape[k] != src.shape[k])
        return BindError{"incompatible concat dimensions"};
    if (offsets[i] != result.rowPitch ||
        __builtin_add_overflow(shape[axis], src.shape[axis], &shape[axis]) ||
        __builtin_add_overflow(result.rowPitch, src.bytes / result.rowCount,
                               &result.rowPitch))
      return BindError{"invalid concat byte offset or row size"};
    result.regions.push_back({1, result.rowCount, src.bytes / result.rowCount});
  }
  if (!footprint(result.destination))
    return BindError{"concat byte footprint overflow"};
  result.prefixes = offsets;
  return result;
}

std::variant<PlacementLayout, BindError>
PlacementLayout::bindBacking(const BoundPlan &plan,
                             const std::vector<int64_t> &shape) {
  PlacementLayout result;
  auto &dst = result.destination;
  dst.shape = shape;
  dst.width = plan.elementSize;
  if (shape.empty() || shape.size() > 64 ||
      (dst.width != 2 && dst.width != 4) || !footprint(dst) || plan.typed ||
      !plan.padRegions.empty() || plan.totalBytes != dst.bytes ||
      plan.extents.size() != 1 ||
      plan.extents.front() != dst.bytes / dst.width ||
      plan.srcStrides.size() != 1 || plan.srcStrides.front() != 1 ||
      plan.dstStrides.size() != 1 || plan.dstStrides.front() != 1)
    return BindError{"expected a dense identity backing plan"};
  result.sources.push_back(dst);
  result.rowPitch = dst.bytes;
  result.regions.push_back({1, 1, dst.bytes});
  result.prefixes.push_back(0);
  return result;
}

std::optional<std::string>
PlacementLayout::execute(const std::vector<BufferView> &inputs,
                         const BufferView &output, void *stream,
                         std::shared_ptr<void> owners) const {
  auto matches = [](const BufferView &view, const WindowTensor &tensor) {
    if (view.offsetBytes || view.extents != tensor.shape ||
        view.elementSize != tensor.width ||
        !validBuffer(reinterpret_cast<const void *>(view.base), tensor.bytes,
                     tensor) ||
        std::holds_alternative<TransferError>(viewSpanBytes(view, "placement")))
      return false;
    int64_t stride = 1;
    for (size_t i = tensor.shape.size(); i-- > 0;) {
      if (tensor.shape[i] > 1 && view.strides[i] != stride)
        return false;
      stride *= tensor.shape[i];
    }
    return true;
  };
  if (inputs.size() != sources.size() || !matches(output, destination))
    return "placement destination or source count mismatch";
  WindowProgram::Output out{reinterpret_cast<void *>(output.base),
                            static_cast<size_t>(destination.bytes)};
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input = inputs[i];
    if (input.kind != MemoryKind::Host || !matches(input, sources[i]))
      return "placement source descriptor mismatch";
    if (overlaps(out, reinterpret_cast<void *>(input.base), sources[i].bytes))
      return "placement destination overlaps a source";
  }
  if (output.kind == MemoryKind::Cuda) {
#ifdef RELOC_ENABLE_CUDA
    return executeCuda(inputs, output, stream, std::move(owners));
#else
    (void)stream;
    (void)owners;
    return "placement requires a CUDA build";
#endif
  }
  if (stack) {
    for (const auto &box : stack->fills)
      for (int64_t p = 0; p < box.planes; ++p)
        for (int64_t y = 0; y < box.rows; ++y)
          std::memset(
              reinterpret_cast<void *>(output.base + box.offset +
                                       (p * box.planeRows + y) * box.pitch),
              0, box.width);
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto [planes, rows, width] = regions[i];
    for (int64_t plane = 0; plane < planes; ++plane)
      for (int64_t row = 0; row < rows; ++row)
        std::memcpy(
            reinterpret_cast<void *>(output.base + prefixes[i] +
                                     (plane * rowCount + row) * rowPitch),
            reinterpret_cast<void *>(inputs[i].base +
                                     (plane * rows + row) * width),
            width);
  }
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

// Normalize one nonempty rectangle per plane. Every product is bounded
// by the already checked dense slot footprint. A full-height rectangle
// joins successive planes vertically. A full-width rectangle can instead
// use one plane per row, provided the plane pitch fits a CUDA pitch limit.
static PlacementLayout::Box stackBox(int64_t offset, int64_t width,
                                     int64_t rows, int64_t planes,
                                     int64_t pitch, int64_t planeRows) {
  if (planes == 1 || rows == planeRows) {
    rows *= planes;
    if (width == pitch)
      return {offset, width * rows, 1, 1, width * rows, 1};
    return {offset, width, rows, 1, pitch, rows};
  }
  if (width == pitch && pitch * planeRows <= INT32_MAX)
    return {offset, width * rows, planes, 1, pitch * planeRows, planes};
  return {offset, width, rows, planes, pitch, planeRows};
}

std::variant<PlacementLayout, BindError>
WindowProgram::bindPaddedStack(const std::vector<int64_t> &offsets,
                               bool paddingOnly, bool specialize) const {
  // stackLayouts proves input order and two disjoint, gap-free slots.
  auto bound = stackLayouts(offsets);
  if (auto *error = std::get_if<BindError>(&bound))
    return *error;
  const auto &slot = destinations.front().tensor;
  if (sources.size() != 2 || slot.shape.size() != 3 || slot.width != 4)
    return BindError{"expected two FP32 CHW stack slots"};
  PlacementLayout result;
  result.destination = slot;
  auto &shape = result.destination.shape;
  shape.insert(shape.begin(), 2);
  if (!footprint(result.destination))
    return BindError{"stack byte footprint overflow"};
  auto &stack = result.stack.emplace();
  const auto batchBytes = result.destination.bytes;
  if (!paddingOnly)
    stack.fills.push_back({0, batchBytes, 1, 1, batchBytes, 1});
  result.rowCount = slot.shape[1];
  result.rowPitch = slot.shape[2] * slot.width;
  result.prefixes = offsets;
  result.sources = sources;
  const auto &plans = std::get<std::vector<BoundPlan>>(bound);
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto &src = sources[i];
    if (!topLeftImage(plans[i], src, slot))
      return BindError{"expected dense CHW with zero right/bottom padding"};
    const auto planes = src.shape[0], rows = src.shape[1];
    const auto width = src.shape[2] * src.width;
    const auto pitch = result.rowPitch, height = result.rowCount;
    result.regions.push_back({planes, rows, width});
    if (specialize)
      stack.uploads.push_back(
          stackBox(offsets[i], width, rows, planes, pitch, height));
    stack.copyCalls += specialize ? 1 : planes;
    if (paddingOnly) {
      // Right covers only the live rows. Bottom owns all remaining
      // rows, including the bottom-right corner, exactly once.
      if (width < pitch)
        stack.fills.push_back(stackBox(offsets[i] + width, pitch - width, rows,
                                       planes, pitch, height));
      if (rows < height)
        stack.fills.push_back(stackBox(offsets[i] + rows * pitch, pitch,
                                       height - rows, planes, pitch, height));
    }
  }
  for (const auto &box : stack.fills)
    stack.zeroBytes += box.width * box.rows * box.planes;
  return result;
}

std::variant<PlacementLayout, BindError>
WindowProgram::bindCompactStack(const std::vector<int64_t> &offsets) const {
  // Check the original padded batch and operand order. Only the new
  // transfer destination uses compact offsets.
  auto bound = stackLayouts(offsets);
  if (auto *error = std::get_if<BindError>(&bound))
    return *error;
  if (sources.size() != 2 || destinations.front().tensor.shape.size() != 3 ||
      destinations.front().tensor.width != 4)
    return BindError{"expected two FP32 CHW stack slots"};

  PlacementLayout result;
  result.sources = sources;
  auto &stack = result.stack.emplace();
  int64_t bytes = 0;
  for (const auto &src : sources) {
    if (src.shape.size() != 3 || src.width != 4 ||
        src.bytes > INT64_MAX - bytes)
      return BindError{"invalid compact FP32 image footprint"};
    result.prefixes.push_back(bytes);
    result.regions.push_back({1, 1, src.bytes});
    stack.uploads.push_back({bytes, src.bytes, 1, 1, src.bytes, 1});
    ++stack.copyCalls;
    bytes += src.bytes;
  }
  result.rowPitch = bytes;
  result.destination = {{bytes / 4}, 4, bytes};
  return result;
}

const BoundPlan *WindowProgram::transferLayout() const {
  return programs.size() == 1 ? transferLayout(0) : nullptr;
}

const BoundPlan *WindowProgram::transferLayout(size_t index) const {
  if (index >= programs.size() || sources.size() != 1)
    return nullptr;
  auto *layout = std::get_if<BoundPlan>(&programs[index]);
  return layout && layout->padRegions.empty() ? layout : nullptr;
}

std::variant<BufferView, BindError>
WindowProgram::bindSource(BufferView source) const {
  if (!transferLayout())
    return BindError{"expected one layout-only window without padding"};
  return bindSource(source, 0);
}

std::variant<BufferView, BindError>
WindowProgram::bindSource(BufferView source, size_t index) const {
  auto *layout = transferLayout(index);
  if (!layout)
    return BindError{"expected layout-only window without padding"};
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
  source.offsetBytes = destinations[index].base * input.width;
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
