#include "reloc/bind/Placement.h"
#include "../WindowInternal.h"

namespace reloc {
using namespace window_detail;
namespace {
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

std::variant<CompactPlacement, BindError>
CompactPlacement::bind(const PlacementLayout &layout, int device,
                       size_t scratchBytes) {
  // Only bindCompactStack produces a flat stack with two uploads.
  const auto &dst = layout.destination;
  if (!layout.stack || layout.sources.size() != 2 ||
      layout.stack->uploads.size() != 2 || !layout.stack->fills.empty() ||
      dst.shape.size() != 1 || dst.width != 4)
    return BindError{"expected a compact stack layout"};
  if (static_cast<uint64_t>(dst.bytes) > scratchBytes)
    return BindError{"compact stack exceeds scratch budget"};

  auto source = [](const WindowTensor &src) {
    TensorLayout spec{src.shape, {}, src.width};
    int64_t stride = 1;
    spec.strides.resize(src.shape.size());
    for (size_t i = src.shape.size(); i-- > 0;) {
      spec.strides[i] = stride;
      stride *= src.shape[i]; // bounded by the checked footprint
    }
    return bindTensor(std::move(spec), OffsetPolicy::Zero, "placement input");
  };
  auto first = source(layout.sources[0]);
  auto second = source(layout.sources[1]);
  auto output =
      bindTensor({dst.shape, {1}, dst.width, MemoryKind::Cuda, device},
                 OffsetPolicy::Zero, "placement output");
  for (const auto *bound : {&first, &second, &output})
    if (auto *error = std::get_if<TransferError>(bound))
      return BindError{error->message};
  return CompactPlacement(layout,
                          {std::get<TensorSpec>(std::move(first)),
                           std::get<TensorSpec>(std::move(second))},
                          std::get<TensorSpec>(std::move(output)));
}
} // namespace reloc
