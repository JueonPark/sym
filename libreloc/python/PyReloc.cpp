//===- PyReloc.cpp - pybind11 bindings for libreloc -----------------------===//
//
// The Python surface of P2 (issue #46): load_plan/bind plus the host and
// CUDA executors. Pointers cross this boundary as integers (issue #40
// design decision 2); torch/numpy mapping lives in pure Python
// (pyreloc/torch_interop.py) so libtorch is never linked. Decode/bind
// failures surface as pyreloc.DecodeError / pyreloc.BindError carrying the
// C++ diagnostic string.
//
//===----------------------------------------------------------------------===//

#include "reloc/Ablation.h"
#include "reloc/Bind.h"
#include "reloc/CostModel.h"
#include "reloc/D2HCandidates.h"
#include "reloc/Decode.h"
#include "reloc/Dispatch.h"
#include "reloc/Execute.h"
#include "reloc/GatherPool.h"
#include "reloc/HostBackend.h"
#include "reloc/Pipeline.h"
#include "reloc/TypedExecute.h"
#include "reloc/Window.h"
#ifdef RELOC_ENABLE_CUDA
#include "reloc/CudaBackend.h"
#endif

#include "PyCostEvaluator.h"
#include "PyDispatch.h"
#include "PyPinning.h"
#include "PyPrefold.h"
#include "PyTransfer.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace {

struct DecodeException : std::runtime_error {
  using std::runtime_error::runtime_error;
};

py::list describeD2H(const reloc::D2HPlan &plan, bool triton, bool pinned,
                     uint64_t maxDeviceBytes, uint64_t maxPinnedBytes,
                     const std::string &pinning, uint64_t minPinnedBytes,
                     std::optional<uint32_t> forceCut, bool allowTriton) {
  using namespace reloc::costmodel;
  if (forceCut && *forceCut >= plan.cuts.size())
    throw py::value_error("force_cut must be a boundary from 0 to 5");
  D2HPolicy policy{maxDeviceBytes, maxPinnedBytes, parsePinning(pinning),
                   minPinnedBytes, forceCut,       allowTriton};
  py::list rows;
  for (const auto &row :
       reloc::costmodel::describeD2H(plan, {triton, pinned}, policy)) {
    py::dict out;
    if (auto *error =
            std::get_if<reloc::dispatch::Exclusion>(&row.availability)) {
      out["id"] = error->id;
      out["reason"] = error->reason;
    } else {
      out["id"] =
          std::get<reloc::dispatch::Implementation>(row.availability).id;
      out["reason"] = py::none();
    }
    out["provider"] = row.provider();
    out["revision"] = row.revision;
    out["implementation"] = D2HCandidate::implementation(row.fused);
    out["fused"] = row.fused;
    out["pinned"] = row.pinned;
    out["cut"] = row.cut;
    out["wire_dtype"] = row.wireType == reloc::D2HType::FP16   ? "float16"
                        : row.wireType == reloc::D2HType::FP32 ? "float32"
                                                               : "uint8";
    out["expected_bytes"] = row.wireBytes;
    out["device_bytes"] = row.deviceBytes;
    out["pinned_bytes"] = row.pinnedBytes;
    out["allocations"] = row.buffers.size() - 1;
    auto work = row.work();
    out["gpu_launches"] = work.gpuLaunches;
    out["cpu_passes"] = work.cpuPasses;
    out["gpu_bytes_per_element"] = work.gpuBytesPerElement;
    out["cpu_bytes_per_element"] = work.cpuBytesPerElement;
    rows.append(out);
  }
  return rows;
}

reloc::RelocationPlan loadPlan(const py::bytes &data) {
  std::string buf = data;
  auto result = reloc::decodePlan(reinterpret_cast<const uint8_t *>(buf.data()),
                                  buf.size());
  if (auto *err = std::get_if<reloc::DecodeError>(&result))
    throw DecodeException("decode error at byte offset " +
                          std::to_string(err->offset) + ": " + err->message);
  return std::get<reloc::RelocationPlan>(std::move(result));
}

uint32_t planElementSize(const reloc::RelocationPlan &plan) {
  return plan.dst.elementType.bitwidth / 8;
}

struct BindException : std::runtime_error {
  using std::runtime_error::runtime_error;
};

//===----------------------------------------------------------------------===//
// Typed plans (C3, issue #143): Torch-free load/bind metadata.
//===----------------------------------------------------------------------===//

std::string dtypeName(reloc::ElementType type) {
  switch (type.kind) {
  case reloc::ElementTypeKind::Float:
    return "float" + std::to_string(type.bitwidth);
  case reloc::ElementTypeKind::BFloat:
    return "bfloat" + std::to_string(type.bitwidth);
  case reloc::ElementTypeKind::Integer:
    return "int" + std::to_string(type.bitwidth);
  case reloc::ElementTypeKind::Index:
    return "index";
  }
  return "unknown";
}

reloc::ElementType parseDtype(const std::string &name) {
  static const std::pair<const char *, reloc::ElementType> table[] = {
      {"float16", {reloc::ElementTypeKind::Float, 16}},
      {"float32", {reloc::ElementTypeKind::Float, 32}},
      {"float64", {reloc::ElementTypeKind::Float, 64}},
      {"bfloat16", {reloc::ElementTypeKind::BFloat, 16}},
      {"int8", {reloc::ElementTypeKind::Integer, 8}},
      {"int16", {reloc::ElementTypeKind::Integer, 16}},
      {"int32", {reloc::ElementTypeKind::Integer, 32}},
      {"int64", {reloc::ElementTypeKind::Integer, 64}},
  };
  for (const auto &entry : table)
    if (name == entry.first)
      return entry.second;
  throw py::value_error("unknown parameter dtype '" + name +
                        "' (expected float16/float32/float64/bfloat16/"
                        "int8/int16/int32/int64)");
}

const char *transformName(reloc::ValueTransformKind kind) {
  switch (kind) {
  case reloc::ValueTransformKind::Cast:
    return "cast";
  case reloc::ValueTransformKind::Quantize:
    return "quantize";
  case reloc::ValueTransformKind::Dequantize:
    return "dequantize";
  }
  return "unknown";
}

const char *policyName(reloc::NumericPolicyKind kind) {
  switch (kind) {
  case reloc::NumericPolicyKind::IeeeRne:
    return "ieee_rne";
  case reloc::NumericPolicyKind::Exact:
    return "exact";
  case reloc::NumericPolicyKind::SymmetricRne:
    return "symmetric_rne";
  case reloc::NumericPolicyKind::Affine:
    return "affine";
  }
  return "unknown";
}

const char *signednessName(reloc::Signedness signedness) {
  switch (signedness) {
  case reloc::Signedness::Signless:
    return "signless";
  case reloc::Signedness::Signed:
    return "signed";
  case reloc::Signedness::Unsigned:
    return "unsigned";
  }
  return "unknown";
}

py::object describeParam(const reloc::StageParam &param) {
  if (param.kind == reloc::ParamKind::None)
    return py::none();
  py::dict out;
  out["kind"] = param.kind == reloc::ParamKind::Inline ? "inline" : "binding";
  out["dtype"] = dtypeName(param.elementType);
  out["rank"] = static_cast<int>(param.rank);
  if (param.kind == reloc::ParamKind::Inline)
    out["count"] = param.inlineBits.size();
  else
    out["name"] = param.bindingName;
  return std::move(out);
}

reloc::TypedRelocationPlan loadTypedPlan(const py::bytes &data) {
  std::string buf = data;
  auto result = reloc::decodeTypedPlan(
      reinterpret_cast<const uint8_t *>(buf.data()), buf.size());
  if (auto *err = std::get_if<reloc::DecodeError>(&result))
    throw DecodeException("decode error at byte offset " +
                          std::to_string(err->offset) + ": " + err->message);
  return std::get<reloc::TypedRelocationPlan>(std::move(result));
}

py::object wireVersion(const py::bytes &data) {
  std::string buf = data;
  std::optional<uint32_t> version = reloc::peekWireVersion(
      reinterpret_cast<const uint8_t *>(buf.data()), buf.size());
  if (!version)
    return py::none();
  return py::int_(*version);
}

py::list indexedExpr(const reloc::ExprStream &expr,
                     const std::vector<std::string> &symbols) {
  std::vector<py::list> stack;
  for (const auto &token : expr) {
    py::list value;
    if (token.op == reloc::ExprOp::PushConst ||
        token.op == reloc::ExprOp::PushSym) {
      value.append(token.op == reloc::ExprOp::PushConst ? "const" : "symbol");
      if (token.op == reloc::ExprOp::PushConst)
        value.append(token.value);
      else
        value.append(symbols.at(token.value));
    } else {
      py::list rhs = stack.back();
      stack.pop_back();
      py::list lhs = stack.back();
      stack.pop_back();
      const char *name = token.op == reloc::ExprOp::Add        ? "add"
                         : token.op == reloc::ExprOp::Sub      ? "add"
                         : token.op == reloc::ExprOp::Mul      ? "mul"
                         : token.op == reloc::ExprOp::FloorDiv ? "floordiv"
                                                               : "mod";
      value.append(name);
      value.append(lhs);
      if (token.op == reloc::ExprOp::Sub) {
        py::list negative;
        negative.append("mul");
        py::list minusOne;
        minusOne.append("const");
        minusOne.append(-1);
        negative.append(minusOne);
        negative.append(rhs);
        value.append(negative);
      } else if (token.op == reloc::ExprOp::FloorDiv ||
                 token.op == reloc::ExprOp::Mod) {
        if (py::cast<std::string>(rhs[0]) != "const")
          throw py::value_error("indexed metadata requires constant divisors");
        value.append(rhs[1]);
      } else
        value.append(rhs);
    }
    stack.push_back(std::move(value));
  }
  return stack.back();
}

py::dict indexedMetadata(const reloc::IndexedRelocationPlan &plan) {
  py::dict result;
  for (auto pair : {std::make_pair("source", &plan.source),
                    std::make_pair("indices", &plan.indices),
                    std::make_pair("result", &plan.result)}) {
    py::dict descriptor;
    py::list shape;
    for (const auto &expr : pair.second->extents)
      shape.append(indexedExpr(expr, plan.symbols));
    descriptor["shape"] = shape;
    descriptor["dtype"] = dtypeName(pair.second->elementType);
    result[pair.first] = descriptor;
  }
  result["axis"] = plan.axis;
  if (plan.embedding)
    result["embedding"] = true;
  if (plan.takeAlong)
    result["take_along_dim"] = true;
  result["policy"] = policyName(plan.policy);
  return result;
}

py::list typedStages(const reloc::TypedRelocationPlan &plan) {
  py::list out;
  for (const reloc::ValueStage &stage : plan.stages) {
    py::dict entry;
    entry["transform"] = transformName(stage.transform);
    entry["policy"] = policyName(stage.policy);
    entry["input"] = dtypeName(stage.input.type);
    entry["input_signedness"] = signednessName(stage.input.signedness);
    entry["output"] = dtypeName(stage.output.type);
    entry["output_signedness"] = signednessName(stage.output.signedness);
    entry["rank"] = stage.shape.size();
    entry["axis"] = stage.axis;
    entry["has_channel"] = stage.hasChannel;
    entry["scale"] = describeParam(stage.scale);
    entry["zero_point"] = describeParam(stage.zeroPoint);
    out.append(std::move(entry));
  }
  return out;
}

/// Runtime parameter declarations in first-declaration order (one entry
/// per name; the decoder guarantees consistent redeclarations).
py::list typedParameters(const reloc::TypedRelocationPlan &plan) {
  py::list out;
  std::vector<std::string> seen;
  for (size_t k = 0; k < plan.stages.size(); ++k) {
    const reloc::ValueStage &stage = plan.stages[k];
    for (const auto &[param, role] :
         {std::pair<const reloc::StageParam *, const char *>{&stage.scale,
                                                             "scale"},
          std::pair<const reloc::StageParam *, const char *>{&stage.zeroPoint,
                                                             "zero_point"}}) {
      if (param->kind != reloc::ParamKind::Binding)
        continue;
      if (std::find(seen.begin(), seen.end(), param->bindingName) != seen.end())
        continue;
      seen.push_back(param->bindingName);
      py::dict entry;
      entry["name"] = param->bindingName;
      entry["dtype"] = dtypeName(param->elementType);
      entry["rank"] = static_cast<int>(param->rank);
      entry["stage"] = k;
      entry["role"] = role;
      out.append(std::move(entry));
    }
  }
  return out;
}

reloc::TypedBoundPlan
bindTypedPlan(const reloc::TypedRelocationPlan &plan,
              const std::map<std::string, int64_t> &symbols,
              const py::dict &parameters) {
  reloc::ParameterMap values;
  for (auto item : parameters) {
    std::string name = py::cast<std::string>(item.first);
    py::tuple spec = py::cast<py::tuple>(item.second);
    if (spec.size() != 3)
      throw py::value_error("parameter '" + name +
                            "' must be a (dtype, extents, bytes) tuple");
    reloc::ParameterValue value;
    value.elementType = parseDtype(py::cast<std::string>(spec[0]));
    value.extents = py::cast<std::vector<int64_t>>(spec[1]);
    std::string bytes = py::cast<py::bytes>(spec[2]);
    value.bytes.assign(bytes.begin(), bytes.end());
    values[name] = std::move(value);
  }
  auto result = reloc::bindTyped(plan, symbols, values);
  if (auto *err = std::get_if<reloc::BindError>(&result))
    throw BindException(err->message);
  return std::get<reloc::TypedBoundPlan>(std::move(result));
}

py::list boundCuts(const reloc::TypedBoundPlan &bound) {
  py::list out;
  for (const reloc::StageFootprint &cut : bound.cuts) {
    py::dict entry;
    entry["boundary"] = cut.boundary;
    entry["dtype"] = dtypeName(cut.elementType);
    entry["elements"] = cut.elements;
    entry["bytes"] = cut.bytes;
    out.append(std::move(entry));
  }
  return out;
}

py::object describeBound(const reloc::BoundParameter &param) {
  if (!param.present)
    return py::none();
  py::dict out;
  out["dtype"] = dtypeName(param.elementType);
  out["length"] = param.length;
  out["bytes"] = param.bytes.size();
  out["binding"] = param.bindingName.empty()
                       ? py::object(py::none())
                       : py::object(py::str(param.bindingName));
  return std::move(out);
}

py::list boundStages(const reloc::TypedBoundPlan &bound) {
  py::list out;
  for (const reloc::BoundStage &stage : bound.stages) {
    py::dict entry;
    entry["transform"] = transformName(stage.transform);
    entry["policy"] = policyName(stage.policy);
    entry["input"] = dtypeName(stage.input.type);
    entry["output"] = dtypeName(stage.output.type);
    entry["shape"] = stage.shape;
    entry["axis"] = stage.axis;
    entry["has_channel"] = stage.hasChannel;
    entry["scale"] = describeBound(stage.scale);
    entry["zero_point"] = describeBound(stage.zeroPoint);
    out.append(std::move(entry));
  }
  return out;
}

/// The layout-only executors never run the layout of a typed plan.
void rejectTypedLayout(const reloc::BoundPlan &b, const char *what) {
  if (b.typed)
    throw py::value_error(
        std::string(what) +
        ": the bound plan is the layout of a typed plan; layout-only "
        "executors would copy source-width bytes into a destination-width "
        "allocation (typed execution is R3's dispatch)");
}

const char *strategyName(reloc::Strategy s) {
  switch (s) {
  case reloc::Strategy::Auto:
    return "auto";
  case reloc::Strategy::ViewNoCopy:
    return "view_no_copy";
  case reloc::Strategy::SingleThreadSimd:
    return "single_thread_simd";
  case reloc::Strategy::MultiThreadTiled:
    return "multi_thread_tiled";
  case reloc::Strategy::ChunkedPipeline:
    return "chunked_pipeline";
  }
  return "unknown";
}

reloc::Strategy parseStrategy(const std::string &name) {
  for (reloc::Strategy s :
       {reloc::Strategy::Auto, reloc::Strategy::ViewNoCopy,
        reloc::Strategy::SingleThreadSimd, reloc::Strategy::MultiThreadTiled,
        reloc::Strategy::ChunkedPipeline})
    if (name == strategyName(s))
      return s;
  throw py::value_error("unknown strategy '" + name +
                        "' (expected auto/view_no_copy/single_thread_simd/"
                        "multi_thread_tiled/chunked_pipeline)");
}

// Byte span a source buffer must cover: max element offset reachable via
// srcStrides over the valid index space, plus one element.
size_t minSrcBytes(const reloc::BoundPlan &b) {
  int64_t maxOff = 0;
  for (size_t k = 0; k < b.extents.size(); ++k)
    maxOff += (b.extents[k] - 1) * b.srcStrides[k];
  return static_cast<size_t>(maxOff + 1) * b.elementSize;
}

int64_t validElements(const reloc::BoundPlan &b) {
  int64_t n = 1;
  for (int64_t e : b.extents)
    n *= e;
  return n;
}

// Validate a (ptr, nbytes) pair against a required byte count. Runs with
// the GIL held (before any release), so py::value_error is safe.
void checkBuffer(const char *what, uintptr_t ptr, size_t nbytes,
                 size_t required) {
  if (ptr == 0)
    throw py::value_error(std::string(what) + " pointer is null");
  if (nbytes < required)
    throw py::value_error(std::string(what) +
                          " buffer too small: " + std::to_string(nbytes) +
                          " bytes, plan requires " + std::to_string(required));
}

// Shared validation for the gather-parallelism kwargs. Runs with the GIL
// held (before any release), so py::value_error is safe. gather_pool wins
// over gather_threads when both are given.
void checkGatherArgs(int gatherThreads,
                     const std::shared_ptr<reloc::GatherPool> &pool) {
  if (gatherThreads < 0)
    throw py::value_error("gather_threads must be >= 0 (0 = all cores)");
  if (pool && pool->closed())
    throw py::value_error("gather_pool is closed");
}

reloc::BoundPlan bindPlan(const reloc::RelocationPlan &plan,
                          const std::map<std::string, int64_t> &symbols,
                          const std::string &strategy,
                          const reloc::costmodel::CostModel *model,
                          double wireRatio, int k, int64_t nReuse) {
  auto result = reloc::bind(plan, symbols, parseStrategy(strategy), model,
                            wireRatio, k, nReuse);
  if (auto *err = std::get_if<reloc::BindError>(&result))
    throw BindException(err->message);
  return std::get<reloc::BoundPlan>(std::move(result));
}

void relocateHost(const reloc::BoundPlan &b, uintptr_t srcPtr, size_t srcBytes,
                  uintptr_t dstPtr, size_t dstBytes, int gatherThreads,
                  std::shared_ptr<reloc::GatherPool> gatherPool) {
  rejectTypedLayout(b, "relocate");
  checkBuffer("src", srcPtr, srcBytes, minSrcBytes(b));
  checkBuffer("dst", dstPtr, dstBytes, static_cast<size_t>(b.totalBytes));
  checkGatherArgs(gatherThreads, gatherPool);
  const void *src = reinterpret_cast<const void *>(srcPtr);
  void *dst = reinterpret_cast<void *>(dstPtr);
  py::gil_scoped_release release;
  switch (b.strategy) {
  case reloc::Strategy::MultiThreadTiled:
    reloc::executeH2DThreaded(b, src, dst);
    break;
  case reloc::Strategy::ChunkedPipeline: {
    reloc::HostBackend backend(2);
    if (gatherPool)
      reloc::executeH2DPipelined(b, src, dst, backend, /*nBuffers=*/2,
                                 /*chunkSizeOverride=*/0, *gatherPool);
    else
      reloc::executeH2DPipelined(b, src, dst, backend, /*nBuffers=*/2,
                                 /*chunkSizeOverride=*/0,
                                 static_cast<unsigned>(gatherThreads));
    break;
  }
  default:
    // Auto / ViewNoCopy / SingleThreadSimd all materialize via the
    // single-thread copy (a no_copy view has nothing to publish across a
    // language boundary that handed us a destination buffer).
    reloc::executeH2D(b, src, dst);
    break;
  }
}

void relocateInverseHost(const reloc::BoundPlan &b, uintptr_t dstPtr,
                         size_t dstBytes, uintptr_t srcPtr, size_t srcBytes) {
  rejectTypedLayout(b, "relocate_inverse");
  checkBuffer("dst", dstPtr, dstBytes, static_cast<size_t>(b.totalBytes));
  checkBuffer("src(out)", srcPtr, srcBytes, minSrcBytes(b));
  const void *dst = reinterpret_cast<const void *>(dstPtr);
  void *src = reinterpret_cast<void *>(srcPtr);
  py::gil_scoped_release release;
  reloc::executeD2H(b, dst, src);
}

void h2dCuda(const reloc::BoundPlan &b, uintptr_t srcPtr, size_t srcBytes,
             uintptr_t dstPtr, size_t dstBytes, int nBuffers, int nStreams,
             int gatherThreads, std::shared_ptr<reloc::GatherPool> gatherPool) {
#ifdef RELOC_ENABLE_CUDA
  rejectTypedLayout(b, "h2d");
  checkBuffer("src", srcPtr, srcBytes, minSrcBytes(b));
  checkBuffer("dst", dstPtr, dstBytes, static_cast<size_t>(b.totalBytes));
  checkGatherArgs(gatherThreads, gatherPool);
  const void *src = reinterpret_cast<const void *>(srcPtr);
  void *dst = reinterpret_cast<void *>(dstPtr);
  py::gil_scoped_release release;
  reloc::CudaBackend backend(nStreams);
  if (gatherPool)
    reloc::executeH2DPipelined(b, src, dst, backend, nBuffers,
                               /*chunkSizeOverride=*/0, *gatherPool);
  else
    reloc::executeH2DPipelined(b, src, dst, backend, nBuffers,
                               /*chunkSizeOverride=*/0,
                               static_cast<unsigned>(gatherThreads));
#else
  (void)b, (void)srcPtr, (void)srcBytes, (void)dstPtr, (void)dstBytes;
  (void)nBuffers, (void)nStreams, (void)gatherThreads, (void)gatherPool;
  throw std::runtime_error("pyreloc was built without RELOC_ENABLE_CUDA");
#endif
}

void d2hCuda(const reloc::BoundPlan &b, uintptr_t dstPtr, size_t dstBytes,
             uintptr_t srcPtr, size_t srcBytes, int nBuffers, int nStreams,
             int gatherThreads, std::shared_ptr<reloc::GatherPool> gatherPool) {
#ifdef RELOC_ENABLE_CUDA
  rejectTypedLayout(b, "d2h");
  checkBuffer("dst", dstPtr, dstBytes, static_cast<size_t>(b.totalBytes));
  checkBuffer("src(out)", srcPtr, srcBytes, minSrcBytes(b));
  checkGatherArgs(gatherThreads, gatherPool);
  const void *dst = reinterpret_cast<const void *>(dstPtr);
  void *src = reinterpret_cast<void *>(srcPtr);
  py::gil_scoped_release release;
  reloc::CudaBackend backend(nStreams);
  if (gatherPool)
    reloc::executeD2HPipelined(b, dst, src, backend, nBuffers,
                               /*chunkSizeOverride=*/0, *gatherPool);
  else
    reloc::executeD2HPipelined(b, dst, src, backend, nBuffers,
                               /*chunkSizeOverride=*/0,
                               static_cast<unsigned>(gatherThreads));
#else
  (void)b, (void)dstPtr, (void)dstBytes, (void)srcPtr, (void)srcBytes;
  (void)nBuffers, (void)nStreams, (void)gatherThreads, (void)gatherPool;
  throw std::runtime_error("pyreloc was built without RELOC_ENABLE_CUDA");
#endif
}

py::dict windowTensor(const reloc::WindowTensor &tensor) {
  py::dict descriptor;
  descriptor["shape"] = tensor.shape;
  descriptor["dtype"] = tensor.width == 4 ? "float32" : "float16";
  return descriptor;
}

void runWindows(const reloc::WindowProgram &program,
                const std::vector<py::buffer> &inputs,
                const std::vector<py::buffer> &outputs) {
  if (inputs.size() != program.inputs().size() ||
      outputs.size() != program.results().size())
    throw py::value_error("window buffer count mismatch");
  // Keep each buffer export alive until all the native reads/writes finish.
  std::vector<py::buffer_info> views;
  auto check = [&](const py::buffer &buffer, const reloc::WindowTensor &spec,
                   bool write) {
    views.emplace_back(buffer.request(write));
    auto &view = views.back();
    if (view.itemsize != spec.width ||
        view.format != (spec.width == 4 ? "f" : "e") ||
        view.shape.size() != spec.shape.size())
      throw py::value_error("window dtype or rank mismatch");
    int64_t stride = spec.width;
    for (size_t i = spec.shape.size(); i-- > 0;) {
      if (view.shape[i] != spec.shape[i] ||
          (view.shape[i] > 1 && view.strides[i] != stride))
        throw py::value_error("expected dense window buffer of declared shape");
      stride *= spec.shape[i];
    }
    return view.ptr;
  };
  std::vector<reloc::WindowProgram::Input> sources;
  std::vector<reloc::WindowProgram::Output> destinations;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &spec = program.inputs()[i];
    sources.push_back(
        {check(inputs[i], spec, false), static_cast<size_t>(spec.bytes)});
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &spec = program.results()[i].tensor;
    destinations.push_back(
        {check(outputs[i], spec, true), static_cast<size_t>(spec.bytes)});
  }
  if (auto error = program.execute(sources, destinations))
    throw py::value_error(*error);
}

} // namespace

PYBIND11_MODULE(_pyreloc, m) {
  m.doc() = "libreloc Python bindings (issue #46). Buffers are passed as "
            "(pointer, nbytes) integer pairs -- see pyreloc.torch_interop.";

  py::register_exception<DecodeException>(m, "DecodeError");

  m.def(
      "set_ablation",
      [](const std::string &name, bool enabled) {
        auto knob = reloc::ablation::parse(name);
        if (!knob)
          throw py::value_error("unknown ablation knob '" + name + "'");
        reloc::ablation::set(*knob, enabled);
      },
      py::arg("name"), py::arg("enabled"),
      "Turn one native optimization off (True) or back on (False) for "
      "attribution measurements; results never change, only speed.");
  m.def(
      "ablations",
      [] {
        py::dict out;
        for (size_t i = 0; i < size_t(reloc::ablation::Knob::Count); ++i) {
          auto knob = static_cast<reloc::ablation::Knob>(i);
          out[py::str(reloc::ablation::name(knob))] =
              reloc::ablation::enabled(knob);
        }
        return out;
      },
      "Current state of every ablation knob.");

  py::class_<reloc::RelocationPlan>(m, "PlanHandle")
      .def_property_readonly(
          "symbols", [](const reloc::RelocationPlan &p) { return p.symbols; })
      .def_property_readonly(
          "num_axes",
          [](const reloc::RelocationPlan &p) { return p.axes.size(); })
      .def_property_readonly("element_size", &planElementSize)
      .def_property_readonly("storage_dtypes",
                             [](const reloc::RelocationPlan &p) {
                               return py::make_tuple(
                                   dtypeName(p.src.elementType),
                                   dtypeName(p.dst.elementType));
                             })
      .def_property_readonly(
          "no_copy", [](const reloc::RelocationPlan &p) { return p.noCopy; })
      .def("__repr__", [](const reloc::RelocationPlan &p) {
        std::ostringstream os;
        os << "PlanHandle(symbols=[";
        for (size_t i = 0; i < p.symbols.size(); ++i)
          os << (i ? ", " : "") << "'" << p.symbols[i] << "'";
        os << "], axes=" << p.axes.size()
           << ", element_size=" << planElementSize(p)
           << ", no_copy=" << (p.noCopy ? "True" : "False") << ")";
        return os.str();
      });

  m.def("load_plan", &loadPlan, py::arg("data"),
        "Decode a wire-format-v0 plan blob. Raises DecodeError with the "
        "byte offset and diagnostic on invalid input.");

  py::register_exception<BindException>(m, "BindError");
  py::class_<reloc::PlacementLayout>(m, "PlacementLayout")
      .def_static(
          "bind_backing",
          [](const reloc::BoundPlan &plan, const std::vector<int64_t> &shape) {
            auto bound = reloc::PlacementLayout::bindBacking(plan, shape);
            if (auto *error = std::get_if<reloc::BindError>(&bound))
              throw BindException(error->message);
            return std::get<reloc::PlacementLayout>(std::move(bound));
          })
      .def_property_readonly("rows", &reloc::PlacementLayout::rows)
      .def_property_readonly("pitch", &reloc::PlacementLayout::pitch)
      .def_property_readonly("offsets", &reloc::PlacementLayout::offsets)
      .def_property_readonly(
          "stack_plan",
          [](const reloc::PlacementLayout &layout) {
            using namespace pybind11::literals;
            const auto &plan = layout.stackPlan();
            if (!plan)
              throw py::value_error("expected a padded stack layout");
            std::vector<std::string> copies, fills;
            for (const auto &box : plan->uploads)
              copies.emplace_back(box.mode());
            if (copies.empty())
              copies.assign(layout.offsets().size(), "per_plane");
            for (const auto &box : plan->fills)
              fills.emplace_back(box.mode());
            return py::dict(
                "copy_modes"_a = copies, "copy_calls"_a = plan->copyCalls,
                "fill_modes"_a = fills, "zero_bytes"_a = plan->zeroBytes);
          })
      .def("execute", [](const reloc::PlacementLayout &layout,
                         const std::vector<reloc::BufferView> &inputs,
                         const reloc::BufferView &output, uintptr_t stream,
                         py::tuple owners) {
        if (owners.size() != inputs.size() + 1 ||
            std::any_of(owners.begin(), owners.end(),
                        [](py::handle obj) { return obj.is_none(); }))
          throw py::value_error("expected one owner per placement buffer");
        auto token = std::make_shared<py::tuple>(owners);
        std::optional<std::string> error;
        {
          py::gil_scoped_release release;
          error = layout.execute(inputs, output,
                                 reinterpret_cast<void *>(stream), token);
        }
        if (error)
          throw BindException(*error);
      });
  m.attr("ConcatLayout") = m.attr("PlacementLayout");
  py::class_<reloc::WindowProgram>(m, "WindowProgram")
      .def(
          "bind_padded_stack",
          [](const reloc::WindowProgram &program,
             const std::vector<int64_t> &offsets, bool paddingOnly,
             bool specialize) {
            auto bound =
                program.bindPaddedStack(offsets, paddingOnly, specialize);
            if (auto *error = std::get_if<reloc::BindError>(&bound))
              throw BindException(error->message);
            return std::get<reloc::PlacementLayout>(std::move(bound));
          },
          py::arg("offsets"), py::kw_only(), py::arg("padding_only") = false,
          py::arg("specialize") = false)
      .def("bind_compact_stack",
           [](const reloc::WindowProgram &program,
              const std::vector<int64_t> &offsets) {
             auto bound = program.bindCompactStack(offsets);
             if (auto *error = std::get_if<reloc::BindError>(&bound))
               throw BindException(error->message);
             return std::get<reloc::PlacementLayout>(std::move(bound));
           })
      .def("bind_copies",
           [](const reloc::WindowProgram &program,
              const std::vector<int64_t> &offsets) {
             auto bound = program.bindCopies(offsets);
             if (auto *error = std::get_if<reloc::BindError>(&bound))
               throw BindException(error->message);
             return std::get<reloc::PlacementLayout>(std::move(bound));
           })
      .def("bind_concat",
           [](const reloc::WindowProgram &program, int64_t axis,
              const std::vector<int64_t> &offsets) {
             auto bound = program.bindConcat(axis, offsets);
             if (auto *error = std::get_if<reloc::BindError>(&bound))
               throw BindException(error->message);
             return std::get<reloc::ConcatLayout>(std::move(bound));
           })
      .def_property_readonly("inputs",
                             [](const reloc::WindowProgram &program) {
                               py::list entries;
                               for (const auto &tensor : program.inputs())
                                 entries.append(windowTensor(tensor));
                               return entries;
                             })
      .def_property_readonly("results",
                             [](const reloc::WindowProgram &program) {
                               py::list entries;
                               for (const auto &result : program.results()) {
                                 auto entry = windowTensor(result.tensor);
                                 entry["base"] = result.base;
                                 entry["input"] = result.input;
                                 entry["typed"] = result.typed;
                                 entries.append(entry);
                               }
                               return entries;
                             })
      .def_property_readonly(
          "transfer_axes",
          [](const reloc::WindowProgram &program) {
            auto *layout = program.transferLayout();
            if (!layout)
              throw BindException(
                  "window is not a single layout-only transfer");
            return py::make_tuple(layout->extents, layout->srcStrides);
          })
      .def_property_readonly(
          "transfer_maps",
          [](const reloc::WindowProgram &program) {
            py::list maps;
            for (size_t i = 0; i < program.results().size(); ++i) {
              auto *layout = program.transferLayout(i);
              if (!layout)
                throw BindException(
                    "expected layout-only results from one source");
              maps.append(py::make_tuple(layout->extents, layout->srcStrides));
            }
            return maps;
          })
      .def("bind_sources",
           [](const reloc::WindowProgram &program,
              const reloc::BufferView &source) {
             py::list views;
             for (size_t i = 0; i < program.results().size(); ++i) {
               auto bound = program.bindSource(source, i);
               if (auto *error = std::get_if<reloc::BindError>(&bound))
                 throw BindException(error->message);
               views.append(py::make_tuple(*program.transferLayout(i),
                                           std::get<reloc::BufferView>(bound)));
             }
             return views;
           })
      .def("stack_layouts",
           [](const reloc::WindowProgram &program,
              const std::vector<int64_t> &offsets) {
             auto bound = program.stackLayouts(offsets);
             if (auto *error = std::get_if<reloc::BindError>(&bound))
               throw BindException(error->message);
             return std::get<std::vector<reloc::BoundPlan>>(std::move(bound));
           })
      .def("bind_source",
           [](const reloc::WindowProgram &program,
              const reloc::BufferView &source) {
             auto bound = program.bindSource(source);
             if (auto *error = std::get_if<reloc::BindError>(&bound))
               throw BindException(error->message);
             return py::make_tuple(*program.transferLayout(),
                                   std::get<reloc::BufferView>(bound));
           })
      .def("execute", &runWindows);
  m.def("load_window_program", [](const py::bytes &data) {
    std::string blob = data;
    auto loaded = reloc::WindowProgram::load(
        reinterpret_cast<const uint8_t *>(blob.data()), blob.size());
    if (auto *error = std::get_if<reloc::DecodeError>(&loaded))
      throw DecodeException("window decode error at byte " +
                            std::to_string(error->offset) + ": " +
                            error->message);
    if (auto *error = std::get_if<reloc::BindError>(&loaded))
      throw BindException(error->message);
    return std::get<reloc::WindowProgram>(std::move(loaded));
  });

  py::class_<reloc::BoundPlan>(m, "BoundPlan")
      .def_property_readonly("device_layout_eligible",
                             &reloc::dispatch::deviceLayoutEligible)
      .def_property_readonly(
          "pad_regions",
          [](const reloc::BoundPlan &b) {
            py::list pads;
            for (const auto &p : b.padRegions)
              pads.append(py::make_tuple(p.axis, p.lo, p.hi, p.fillBits));
            return pads;
          })
      .def_property_readonly(
          "extents", [](const reloc::BoundPlan &b) { return b.extents; })
      .def_property_readonly(
          "src_strides", [](const reloc::BoundPlan &b) { return b.srcStrides; })
      .def_property_readonly(
          "dst_strides", [](const reloc::BoundPlan &b) { return b.dstStrides; })
      .def_property_readonly(
          "element_size",
          [](const reloc::BoundPlan &b) { return b.elementSize; })
      .def_property_readonly(
          "total_bytes", [](const reloc::BoundPlan &b) { return b.totalBytes; })
      .def_property_readonly("no_copy",
                             [](const reloc::BoundPlan &b) { return b.noCopy; })
      .def_property_readonly(
          "typed", [](const reloc::BoundPlan &b) { return b.typed; },
          "True for the layout of a typed plan (bind_typed): refused by "
          "relocate/h2d/d2h/make_transfer; typed execution is R3's.")
      .def_property_readonly(
          "strategy",
          [](const reloc::BoundPlan &b) { return strategyName(b.strategy); })
      .def_property_readonly("valid_elements", &validElements)
      .def_property_readonly("min_src_bytes", &minSrcBytes)
      .def_property_readonly(
          "decision",
          [](const reloc::BoundPlan &b) -> py::object {
            if (!b.decision)
              return py::none();
            const reloc::costmodel::MethodDecision &d = *b.decision;
            py::dict out;
            out["method"] = std::string(reloc::costmodel::methodName(d.method));
            out["t_a_ms"] = d.tAMs;
            out["t_b_ms"] = d.tBMs;
            out["threshold_bytes"] = d.thresholdBytes;
            out["pattern"] =
                std::string(reloc::costmodel::patternName(d.pattern));
            out["b_placement"] =
                std::string(reloc::costmodel::placementName(d.bPlacement));
            out["k"] = d.k;
            out["n_reuse"] = d.nReuse;
            return std::move(out);
          },
          "Cost-model decision populated when bind() was given a model and "
          "the calibration had the needed pattern/r keys; None otherwise "
          "(bind-time pricing is t8 + Overlapped -- Bind.cpp step 8).")
      .def("__repr__", [](const reloc::BoundPlan &b) {
        std::ostringstream os;
        os << "BoundPlan(extents=[";
        for (size_t i = 0; i < b.extents.size(); ++i)
          os << (i ? ", " : "") << b.extents[i];
        os << "], total_bytes=" << b.totalBytes << ", strategy='"
           << strategyName(b.strategy) << "')";
        return os.str();
      });

  namespace cmns = reloc::costmodel;
  py::class_<cmns::CostModel>(m, "Calibration",
                              "Parsed costmodel calibration (issue #97).")
      .def_property_readonly("machine", &cmns::CostModel::machine);

  m.def(
      "load_calibration",
      [](const std::string &path) {
        auto r = cmns::CostModel::load(path);
        if (auto *err = std::get_if<std::string>(&r))
          throw py::value_error(*err);
        return std::get<cmns::CostModel>(r);
      },
      py::arg("path"),
      "Load a costmodel calibration (.cal). Raises ValueError with the "
      "parser diagnostic on invalid input.");

  m.def("bind", &bindPlan, py::arg("plan"), py::arg("symbols"),
        py::arg("strategy") = "auto", py::kw_only(),
        py::arg("model") =
            static_cast<const reloc::costmodel::CostModel *>(nullptr),
        py::arg("wire_ratio") = 1.0, py::arg("k") = 1, py::arg("n_reuse") = -1,
        "Bind a plan against {symbol: value}. Raises BindError on symbol "
        "mismatch or violated correctness constraints. With `model`, "
        "populates BoundPlan.decision (bind-time t8/Overlapped pricing); "
        "decision stays None if the calibration lacks the needed keys.");

  m.def(
      "predict",
      [](const cmns::CostModel &cal, const std::string &pattern,
         int64_t srcBytes, double r, int threads, int k, int64_t nReuse,
         bool broadcast, const std::string &bPlacement) {
        cmns::Pattern p;
        if (pattern == "contiguous")
          p = cmns::Pattern::Contiguous;
        else if (pattern == "blocked")
          p = cmns::Pattern::Blocked;
        else if (pattern == "single_element")
          p = cmns::Pattern::SingleElement;
        else if (pattern == "tiled")
          p = cmns::Pattern::Tiled;
        else
          throw py::value_error("unknown pattern '" + pattern + "'");
        cmns::BPlacement bp;
        if (bPlacement == "overlapped")
          bp = cmns::BPlacement::Overlapped;
        else if (bPlacement == "serial")
          bp = cmns::BPlacement::Serial;
        else
          throw py::value_error("unknown b_placement '" + bPlacement +
                                "' (expected 'overlapped' or 'serial')");
        auto d = cmns::decide(cal, p, srcBytes, r, threads, k, nReuse,
                              broadcast, bp);
        if (!d)
          throw py::value_error("calibration lacks keys for pattern '" +
                                pattern + "' at r=" + std::to_string(r) + " t" +
                                std::to_string(threads) + " k" +
                                std::to_string(k));
        py::dict out;
        out["method"] = std::string(cmns::methodName(d->method));
        out["t_a_ms"] = d->tAMs;
        out["t_b_ms"] = d->tBMs;
        out["threshold_bytes"] = d->thresholdBytes;
        out["pattern"] = std::string(cmns::patternName(d->pattern));
        out["b_placement"] = std::string(cmns::placementName(d->bPlacement));
        return out;
      },
      py::arg("calibration"), py::kw_only(), py::arg("pattern"),
      py::arg("src_bytes"), py::arg("r"), py::arg("threads") = 8,
      py::arg("k") = 1, py::arg("n_reuse") = -1, py::arg("broadcast") = false,
      py::arg("b_placement") = "overlapped",
      "Run the C++ cost model. Returns {method, t_a_ms, t_b_ms, "
      "threshold_bytes, pattern, b_placement}.");

  py::class_<reloc::GatherPool, std::shared_ptr<reloc::GatherPool>>(
      m, "GatherPool",
      "Persistent gather/scatter worker pool (issue #65). threads == 0 "
      "resolves to the hardware thread count; the pool owns threads-1 OS "
      "workers (the calling thread is the last worker of each dispatch). "
      "close() joins every worker deterministically -- also usable as a "
      "context manager. Dispatches and close() are serialized internally, "
      "so a pool shared between Python threads is safe -- parallelized "
      "calls simply run one at a time. A closed pool cannot be passed to "
      "relocate/h2d/d2h.")
      .def(py::init([](int threads) {
             if (threads < 0)
               throw py::value_error("threads must be >= 0 (0 = all cores)");
             return std::make_shared<reloc::GatherPool>(
                 static_cast<unsigned>(threads));
           }),
           py::arg("threads") = 0)
      .def_property_readonly("threads", &reloc::GatherPool::threadCount)
      .def_property_readonly("closed", &reloc::GatherPool::closed)
      .def("close", &reloc::GatherPool::close,
           py::call_guard<py::gil_scoped_release>(),
           "Join all workers. Idempotent.")
      .def("__enter__",
           [](const std::shared_ptr<reloc::GatherPool> &p) { return p; })
      .def(
          "__exit__",
          [](reloc::GatherPool &p, const py::object &, const py::object &,
             const py::object &) {
            p.close();
            return false;
          },
          py::call_guard<py::gil_scoped_release>());

  m.def("relocate", &relocateHost, py::arg("bound"), py::arg("src_ptr"),
        py::arg("src_nbytes"), py::arg("dst_ptr"), py::arg("dst_nbytes"),
        py::arg("gather_threads") = 1, py::arg("gather_pool") = nullptr,
        "Host relocation (CPU strategies): src -> dst-layout buffer. "
        "gather_threads / gather_pool parallelize the chunked_pipeline "
        "strategy's per-chunk gather (0 = all cores; a given pool wins).");
  m.def("relocate_inverse", &relocateInverseHost, py::arg("bound"),
        py::arg("dst_ptr"), py::arg("dst_nbytes"), py::arg("src_ptr"),
        py::arg("src_nbytes"),
        "Host inverse: reconstruct the source from a dst-layout buffer.");
  m.def("h2d", &h2dCuda, py::arg("bound"), py::arg("src_ptr"),
        py::arg("src_nbytes"), py::arg("dst_ptr"), py::arg("dst_nbytes"),
        py::arg("n_buffers") = 4, py::arg("n_streams") = 2,
        py::arg("gather_threads") = 1, py::arg("gather_pool") = nullptr,
        "Pinned/stream pipeline H2D (CUDA builds; dst_ptr is a device "
        "pointer). gather_threads/gather_pool parallelize per-chunk gather. "
        "Raises RuntimeError without RELOC_ENABLE_CUDA.");
  m.def("d2h", &d2hCuda, py::arg("bound"), py::arg("dst_ptr"),
        py::arg("dst_nbytes"), py::arg("src_ptr"), py::arg("src_nbytes"),
        py::arg("n_buffers") = 4, py::arg("n_streams") = 2,
        py::arg("gather_threads") = 1, py::arg("gather_pool") = nullptr,
        "Pinned/stream pipeline D2H inverse (CUDA builds; dst_ptr is a "
        "device pointer). gather_threads/gather_pool parallelize per-chunk "
        "scatter. Raises RuntimeError without RELOC_ENABLE_CUDA.");

#ifdef RELOC_ENABLE_CUDA
  m.attr("cuda_enabled") = true;
#else
  m.attr("cuda_enabled") = false;
#endif

  // C3 (issue #143): typed plans. Version dispatch is explicit: load_plan
  // stays v0-only, load_typed_plan is v1-only, wire_version tells them
  // apart. Binding validates the representation and the parameter guards;
  // it never certifies a kernel (see TypedBoundPlan.requirements).
  m.def("wire_version", &wireVersion, py::arg("data"),
        "The wire format version of a plan blob with a valid header (0 = "
        "layout-only, 1 = typed), or None when the header is not a plan.");

  py::class_<reloc::TypedRelocationPlan>(m, "TypedPlanHandle")
      .def_property_readonly(
          "symbols",
          [](const reloc::TypedRelocationPlan &p) { return p.symbols; })
      .def_property_readonly("source_dtype",
                             [](const reloc::TypedRelocationPlan &p) {
                               return dtypeName(p.source.elementType);
                             })
      .def_property_readonly("result_dtype",
                             [](const reloc::TypedRelocationPlan &p) {
                               return dtypeName(p.result.elementType);
                             })
      .def_property_readonly("source_rank",
                             [](const reloc::TypedRelocationPlan &p) {
                               return p.source.extents.size();
                             })
      .def_property_readonly("result_rank",
                             [](const reloc::TypedRelocationPlan &p) {
                               return p.result.extents.size();
                             })
      .def_property_readonly(
          "num_stages",
          [](const reloc::TypedRelocationPlan &p) { return p.stages.size(); })
      .def_property_readonly("layout_axes",
                             [](const reloc::TypedRelocationPlan &p) {
                               return p.layout.axes.size();
                             })
      .def_property_readonly("stages", &typedStages,
                             "Decoded stages: transform, policy, input/output "
                             "dtypes with signedness, rank, axis, channel "
                             "presence and parameter declarations.")
      .def_property_readonly("parameters", &typedParameters,
                             "Runtime parameter declarations (name, dtype, "
                             "rank, first stage, role) in declaration order; "
                             "every one must be supplied to bind_typed.")
      .def_property_readonly(
          "fills",
          [](const reloc::TypedRelocationPlan &p) { return p.fills.size(); })
      .def("__repr__", [](const reloc::TypedRelocationPlan &p) {
        std::ostringstream os;
        os << "TypedPlanHandle(" << dtypeName(p.source.elementType) << " -> "
           << dtypeName(p.result.elementType) << ", stages=" << p.stages.size()
           << ", symbols=[";
        for (size_t i = 0; i < p.symbols.size(); ++i)
          os << (i ? ", " : "") << "'" << p.symbols[i] << "'";
        os << "])";
        return os.str();
      });

  py::class_<reloc::D2HPlan>(m, "D2HPlan")
      .def_readonly("shape", &reloc::D2HPlan::shape)
      .def_readonly("elements", &reloc::D2HPlan::elements)
      .def_readonly("scale", &reloc::D2HPlan::scale)
      .def_readonly("original_cut", &reloc::D2HPlan::originalCut)
      .def_property_readonly("cuts",
                             [](const reloc::D2HPlan &p) { return p.cuts; })
      .def_property_readonly("stages",
                             [](const reloc::D2HPlan &p) {
                               py::list names;
                               for (const auto &stage : p.stages)
                                 names.append(stage.name);
                               return names;
                             })
      .def("describe", &describeD2H, py::kw_only(), py::arg("triton"),
           py::arg("pinned_available") = true,
           py::arg("max_device_bytes") =
               reloc::costmodel::D2HPolicy{}.maxDeviceBytes,
           py::arg("max_pinned_bytes") = 0, py::arg("pinning") = "auto",
           py::arg("min_pinned_bytes") = 0, py::arg("force_cut") = py::none(),
           py::arg("allow_triton") = true,
           "Unpriced snapshots of every blocking D2H path and its first "
           "exclusion.");
  m.def("load_d2h_plan", [](const py::bytes &blob) {
    auto data = static_cast<std::string_view>(blob);
    auto result = reloc::decodeD2HPlan(
        reinterpret_cast<const uint8_t *>(data.data()), data.size());
    if (auto *error = std::get_if<reloc::DecodeError>(&result))
      throw DecodeException("decode error at byte offset " +
                            std::to_string(error->offset) + ": " +
                            error->message);
    return std::get<reloc::D2HPlan>(std::move(result));
  });
  py::class_<reloc::AsyncH2DPlan> upload(m, "AsyncH2DPlan");
  upload.def_readonly("shape", &reloc::AsyncH2DPlan::shape)
      .def_property_readonly(
          "dtype",
          [](const reloc::AsyncH2DPlan &p) { return dtypeName(p.type); })
      .def_readonly("bytes", &reloc::AsyncH2DPlan::bytes);
#ifdef RELOC_ENABLE_CUDA
  py::class_<reloc::PendingUpload>(m, "PendingUpload")
      .def("done", &reloc::PendingUpload::done)
      .def("wait", &reloc::PendingUpload::wait);
  upload.def("submit", [](const reloc::AsyncH2DPlan &plan,
                          const reloc::BufferView &source,
                          const reloc::BufferView &destination,
                          uintptr_t stream, const py::object &sourceOwner) {
    if (sourceOwner.is_none())
      throw py::value_error("expected source storage owner");
    return std::make_unique<reloc::PendingUpload>(
        plan, source, destination, reinterpret_cast<void *>(stream),
        std::make_shared<py::object>(sourceOwner));
  });
#endif
  m.def("load_async_h2d_plan", [](const py::bytes &blob) {
    auto data = static_cast<std::string_view>(blob);
    auto result = reloc::decodeAsyncH2DPlan(
        reinterpret_cast<const uint8_t *>(data.data()), data.size());
    if (auto *error = std::get_if<reloc::DecodeError>(&result))
      throw DecodeException("decode error at byte offset " +
                            std::to_string(error->offset) + ": " +
                            error->message);
    return std::get<reloc::AsyncH2DPlan>(std::move(result));
  });
  py::class_<reloc::MaskedFillPlan>(m, "MaskedFillPlan")
      .def_readonly("shape", &reloc::MaskedFillPlan::shape)
      .def_readonly("mask_shape", &reloc::MaskedFillPlan::maskShape)
      .def_readonly("mask_strides", &reloc::MaskedFillPlan::maskStrides)
      .def_readonly("bitwidth", &reloc::MaskedFillPlan::bitwidth)
      .def_readonly("fill_bits", &reloc::MaskedFillPlan::fillBits)
      .def("bind", [](const reloc::MaskedFillPlan &plan,
                      const py::bytes &mask) {
        auto data = static_cast<std::string_view>(mask);
        auto result = reloc::typed::prepareMaskedFill(
            plan, reinterpret_cast<const uint8_t *>(data.data()), data.size());
        if (auto *error = std::get_if<reloc::typed::ExecutionError>(&result))
          throw BindException(error->message);
        return std::get<reloc::typed::Program>(std::move(result));
      });
  m.def("load_masked_fill_plan", [](const py::bytes &blob) {
    auto data = static_cast<std::string_view>(blob);
    auto result = reloc::decodeMaskedFillPlan(
        reinterpret_cast<const uint8_t *>(data.data()), data.size());
    if (auto *error = std::get_if<reloc::DecodeError>(&result))
      throw DecodeException("decode error at byte offset " +
                            std::to_string(error->offset) + ": " +
                            error->message);
    return std::get<reloc::MaskedFillPlan>(std::move(result));
  });
  py::class_<reloc::IndexedRelocationPlan>(m, "IndexedPlanHandle")
      .def_readonly("symbols", &reloc::IndexedRelocationPlan::symbols)
      .def_property_readonly("metadata", &indexedMetadata);
  py::class_<reloc::IndexedBoundPlan>(m, "IndexedBoundPlan")
      .def_readonly("source_extents", &reloc::IndexedBoundPlan::sourceExtents)
      .def_readonly("indices", &reloc::IndexedBoundPlan::indices,
                    "The bound, range-checked row indices (a copy).")
      .def_property_readonly("result_extents",
                             [](const reloc::IndexedBoundPlan &p) {
                               return p.selected.resultExtents;
                             });
  m.def(
      "load_indexed_plan",
      [](py::bytes bytes) {
        std::string data = bytes;
        auto decoded = reloc::decodeIndexedPlan(
            reinterpret_cast<const uint8_t *>(data.data()), data.size());
        if (auto *error = std::get_if<reloc::DecodeError>(&decoded))
          throw DecodeException("decode error at byte offset " +
                                std::to_string(error->offset) + ": " +
                                error->message);
        return std::get<reloc::IndexedRelocationPlan>(std::move(decoded));
      },
      py::arg("data"));
  m.def(
      "bind_indexed",
      [](const reloc::IndexedRelocationPlan &plan,
         const reloc::SymbolMap &symbols, py::tuple operand) {
        if (operand.size() != 3)
          throw py::value_error(
              "indices must be a (dtype, extents, bytes) tuple");
        reloc::ParameterValue indices;
        indices.elementType = parseDtype(py::cast<std::string>(operand[0]));
        indices.extents = py::cast<std::vector<int64_t>>(operand[1]);
        std::string bytes = py::cast<py::bytes>(operand[2]);
        indices.bytes.assign(bytes.begin(), bytes.end());
        auto bound = reloc::bindIndexed(plan, symbols, indices);
        if (auto *error = std::get_if<reloc::BindError>(&bound))
          throw BindException(error->message);
        return std::get<reloc::IndexedBoundPlan>(std::move(bound));
      },
      py::arg("plan"), py::arg("symbols"), py::arg("indices"));
  m.def(
      "bind_indexed_from_pointer",
      [](const reloc::IndexedRelocationPlan &plan,
         const reloc::SymbolMap &symbols, const std::string &dtype,
         const std::vector<int64_t> &extents, uintptr_t pointer,
         size_t nbytes) {
        if (pointer == 0 && nbytes != 0)
          throw py::value_error("index pointer must not be null");
        std::variant<reloc::IndexedBoundPlan, reloc::BindError> bound;
        {
          // The caller keeps the index buffer alive and unmodified for the
          // duration of this call; indices are copied before returning.
          py::gil_scoped_release release;
          bound = reloc::bindIndexed(plan, symbols, parseDtype(dtype), extents,
                                     reinterpret_cast<const void *>(pointer),
                                     nbytes);
        }
        if (auto *error = std::get_if<reloc::BindError>(&bound))
          throw BindException(error->message);
        return std::get<reloc::IndexedBoundPlan>(std::move(bound));
      },
      py::arg("plan"), py::arg("symbols"), py::arg("dtype"), py::arg("extents"),
      py::arg("pointer"), py::arg("nbytes"),
      "bind_indexed over a caller-owned little-endian index buffer (no "
      "intermediate bytes object); the buffer must stay valid and unchanged "
      "until this returns.");

  m.def("load_typed_plan", &loadTypedPlan, py::arg("data"),
        "Decode a wire-format-v1 typed plan blob. Raises DecodeError with "
        "the byte offset and diagnostic on invalid input, including a v0 "
        "blob (use load_plan for those).");

  py::class_<reloc::TypedBoundPlan>(m, "TypedBoundPlan")
      .def_property_readonly(
          "source_bytes",
          [](const reloc::TypedBoundPlan &b) { return b.sourceBytes; },
          "Bytes of the caller's source tensor (before any pad).")
      .def_property_readonly(
          "destination_bytes",
          [](const reloc::TypedBoundPlan &b) { return b.destinationBytes; },
          "Bytes of the padded result tensor (== layout.total_bytes).")
      .def_property_readonly(
          "parameter_bytes",
          [](const reloc::TypedBoundPlan &b) { return b.parameterBytes; },
          "Bytes of every bound parameter, recorded apart from the tensor "
          "footprints.")
      .def_property_readonly("cuts", &boundCuts,
                             "Byte footprint at every stage boundary "
                             "(boundary 0 = the tensor entering stage 0, k = "
                             "the output of stage k, pads included from their "
                             "entry stage). A variant transferring at boundary "
                             "k moves cuts[k]['bytes'] on the wire.")
      .def(
          "wire_bytes",
          [](const reloc::TypedBoundPlan &b, size_t boundary) {
            if (boundary >= b.cuts.size())
              throw py::value_error("boundary out of range");
            return b.cuts[boundary].bytes;
          },
          py::arg("boundary"), "cuts[boundary]['bytes'].")
      .def_property_readonly(
          "requirements",
          [](const reloc::TypedBoundPlan &b) { return b.requirements; },
          "What binding does not certify and R3 must still supply (e.g. "
          "'typed_execution_dispatch').")
      .def_property_readonly(
          "layout", [](const reloc::TypedBoundPlan &b) { return b.layout; },
          "The bound layout (typed == True): index mapping and fused fills; "
          "refused by the layout-only executors.")
      .def_property_readonly(
          "source_extents",
          [](const reloc::TypedBoundPlan &b) { return b.sourceExtents; })
      .def_property_readonly(
          "result_extents",
          [](const reloc::TypedBoundPlan &b) { return b.resultExtents; })
      .def_property_readonly("source_dtype",
                             [](const reloc::TypedBoundPlan &b) {
                               return dtypeName(b.sourceType);
                             })
      .def_property_readonly("result_dtype",
                             [](const reloc::TypedBoundPlan &b) {
                               return dtypeName(b.resultType);
                             })
      .def_property_readonly("stages", &boundStages)
      .def("__repr__", [](const reloc::TypedBoundPlan &b) {
        std::ostringstream os;
        os << "TypedBoundPlan(source_bytes=" << b.sourceBytes
           << ", destination_bytes=" << b.destinationBytes
           << ", parameter_bytes=" << b.parameterBytes
           << ", stages=" << b.stages.size() << ")";
        return os.str();
      });

  m.def("bind_typed", &bindTypedPlan, py::arg("plan"), py::arg("symbols"),
        py::arg("parameters") = py::dict(),
        "Bind a typed plan against {symbol: value} and {parameter name: "
        "(dtype, extents, bytes)}. The bytes are copied (owned snapshot). "
        "Raises BindError on symbol/parameter mismatches, invalid values, "
        "unsupported descriptors or overflowing footprints.");

  // R2 (issue #146): validated forward transfer requests; Torch-free.
  registerTransferBindings(m);
  registerCostEvaluatorBindings(m);
  registerDispatchBindings(m);
  // T4 Task 3 (issue #137): owned bridge to the existing prefolder; Torch-free.
  registerPrefoldBindings(m);
}
