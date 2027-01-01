//===- Window.h - Static multi-result host window programs ------*- C++ -*-===//
#ifndef RELOC_WINDOW_H
#define RELOC_WINDOW_H

#include "reloc/Decode.h"
#include "reloc/Transfer.h"
#include "reloc/TypedExecute.h"
#include <memory>

namespace reloc {

struct WindowTensor {
  std::vector<int64_t> shape;
  uint32_t width = 0; // Storage width in bytes
  int64_t bytes = 0;
};

struct WindowResult {
  WindowTensor tensor;
  uint32_t input;
  int64_t base; // elements of the original input
  bool typed;
};

/// Checked rectangles in dense storage. Widths, offsets and pitch are
/// in bytes. No invocation pointers are retained.
class PlacementLayout {
public:
  /// Bind a coalesced identity plan as one direct transfer, with no staging.
  static std::variant<PlacementLayout, BindError>
  bindBacking(const BoundPlan &plan, const std::vector<int64_t> &shape);

  int64_t rows() const { return rowCount; }
  int64_t pitch() const { return rowPitch; }
  const std::vector<int64_t> &offsets() const { return prefixes; }
  // A dense source or a zero fill targets this subvolume. Widths and
  // pitches are bytes. The destination plane stride is pitch * planeRows.
  struct Box {
    int64_t offset, width, rows, planes, pitch, planeRows;
    const char *mode() const {
      return planes > 1 ? "3d" : rows > 1 ? "2d" : "contiguous";
    }
  };
  struct StackPlan {
    std::vector<Box> fills, uploads;
    int64_t copyCalls = 0, zeroBytes = 0;
  };
  const std::optional<StackPlan> &stackPlan() const { return stack; }
  std::optional<std::string> execute(const std::vector<BufferView> &inputs,
                                     const BufferView &output, void *stream,
                                     std::shared_ptr<void> owners) const;

private:
  friend class WindowProgram;
  friend class CompactPlacement;
  PlacementLayout() = default;
#ifdef RELOC_ENABLE_CUDA
  std::optional<std::string> executeCuda(const uintptr_t *inputs,
                                         uintptr_t output, int device,
                                         void *stream,
                                         std::shared_ptr<void> owners) const;
#endif
  std::vector<WindowTensor> sources;
  WindowTensor destination;
  struct Region {
    int64_t planes, rows, width;
  };
  std::vector<Region> regions;
  std::vector<int64_t> prefixes;
  int64_t rowCount = 1, rowPitch = 0;
  std::optional<StackPlan> stack;
};

using ConcatLayout = PlacementLayout;

/// Immutable, fully bound v3 region. No pointer or invocation state is cached.
class WindowProgram {
public:
  static std::variant<WindowProgram, DecodeError, BindError>
  load(const uint8_t *data, size_t size);
  const std::vector<WindowTensor> &inputs() const { return sources; }
  const std::vector<WindowResult> &results() const { return destinations; }

  /// Input zero describes the existing destination. Each offset addresses
  /// the top-left cell of the first plane of one source rectangle.
  std::variant<PlacementLayout, BindError>
  bindCopies(const std::vector<int64_t> &offsets) const;

  std::variant<ConcatLayout, BindError>
  bindConcat(int64_t axis, const std::vector<int64_t> &offsets) const;

  /// Return only ordered, undisplaced layouts covering one dense batch.
  std::variant<std::vector<BoundPlan>, BindError>
  stackLayouts(const std::vector<int64_t> &offsets) const;

  /// Zero a fresh NCHW batch and place two dense FP32 images at the
  /// top left of their slots. Only positive-zero right/bottom pads qualify.
  std::variant<PlacementLayout, BindError>
  bindPaddedStack(const std::vector<int64_t> &offsets, bool paddingOnly = false,
                  bool specialize = false) const;

  /// Upload two unpadded FP32 CHW inputs to one flat buffer. The caller
  /// keeps the original pad maps and join in its compute graph.
  std::variant<PlacementLayout, BindError>
  bindCompactStack(const std::vector<int64_t> &offsets) const;

  /// A blocking transfer consumes a single untyped, unpadded result.
  /// Always pair its layout with the displaced view returned by bindSource.
  const BoundPlan *transferLayout() const;
  std::variant<BufferView, BindError> bindSource(BufferView source) const;

  /// Results share a single dense source, with separate displacements.
  const BoundPlan *transferLayout(size_t index) const;
  std::variant<BufferView, BindError> bindSource(BufferView source,
                                                 size_t index) const;

  struct Input {
    const void *data;
    size_t bytes;
  };
  struct Output {
    void *data;
    size_t bytes;
  };
  /// Dense host buffers in signature order. Validate all sizes and aliases
  /// before writing. Callers must retain the buffers until this returns.
  std::optional<std::string> execute(const std::vector<Input> &inputs,
                                     const std::vector<Output> &outputs) const;

private:
  WindowProgram() = default;
  bool identityMap(size_t i) const;
  std::optional<std::string> append(WindowResult result,
                                    const RelocationPlan &layout,
                                    const TypedRelocationPlan *typedPlan);
  std::vector<WindowTensor> sources;
  std::vector<WindowResult> destinations;
  std::vector<std::variant<BoundPlan, typed::Program>> programs;
};
} // namespace reloc
#endif
