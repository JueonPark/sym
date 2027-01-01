// Benchmark only. Replace torch.library.custom_op dispatch in a warmed
// wrapper. Re-enter its exact Python body to hold handle lookup, allocation,
// counters, live validation, uploads, stream wait and ownership constant.
#include <torch/csrc/Device.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/library.h>

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
int64_t calls = 0; // single-threaded probe, increment under the GIL
at::Tensor compact(at::TensorList inputs, const std::string &handle,
                   c10::SymIntArrayRef shape, c10::Device device) {
  py::gil_scoped_acquire lock;
  ++calls;
  py::list tensors, sizes;
  for (const auto &input : inputs)
    tensors.append(py::reinterpret_steal<py::object>(THPVariable_Wrap(input)));
  for (const auto &dim : shape)
    sizes.append(dim.expect_int());
  auto body = py::module_::import("reloc_torch.ops")
                  .attr("compact_stack")
                  .attr("_init_fn");
  auto result = body(tensors, handle, sizes,
                     py::reinterpret_steal<py::object>(THPDevice_New(device)));
  if (!THPVariable_Check(result.ptr()))
    throw std::runtime_error("expected a compact backing");
  return THPVariable_Unpack(result.ptr());
}
} // namespace

TORCH_LIBRARY(bench459, m) {
  m.def("calls() -> int", []() -> int64_t { return calls; });
  m.def("compact_stack(Tensor[] sources, str handle, SymInt[] out_shape, "
        "Device device) -> Tensor");
  m.impl("compact_stack", c10::kCPU, TORCH_FN(compact));
}
