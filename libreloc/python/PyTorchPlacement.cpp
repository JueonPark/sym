//===- PyTorchPlacement.cpp - blocking compact uploads --------------------===//
#include "../src/Trace.h"
#include "TorchBinding.h"
#include "reloc/bind/Placement.h"

#include <c10/cuda/CUDAStream.h>

namespace py = pybind11;

namespace {
class TorchPlacement {
public:
  TorchPlacement(const reloc::PlacementLayout &layout, int device,
                 size_t budget)
      : program_(prepare(layout, device, budget)) {}

  void execute(const py::list &sources, const py::object &out) const {
    if (sources.size() != 2)
      throw py::value_error("compact placement expects two inputs");
    std::array<reloc::StorageBinding, 2> inputs;
    reloc::StorageBinding output;
    {
      reloc::detail::TraceRange range("placement.tensors", 0);
      for (size_t i = 0; i < inputs.size(); ++i)
        inputs[i] =
            checks_.checked(sources[i], program_.input(i), at::kFloat,
                            "compact input", !at::GradMode::is_enabled());
      output =
          checks_.checked(out, program_.output(), at::kFloat, "compact output");
    }
    // Take independent references before releasing the GIL. The caller may
    // reuse the list and completion failures can outlive this invocation.
    auto owners = std::make_shared<py::tuple>(
        py::make_tuple(sources[0], sources[1], out));
    auto stream =
        c10::cuda::getCurrentCUDAStream(program_.output().layout().device);
    std::optional<std::string> error;
    {
      py::gil_scoped_release release;
      error = program_.execute(inputs, output, stream.stream(), owners);
    }
    if (error)
      throw py::value_error(*error);
  }

private:
  static reloc::CompactPlacement prepare(const reloc::PlacementLayout &layout,
                                         int device, size_t budget) {
    auto result = reloc::CompactPlacement::bind(layout, device, budget);
    if (auto *error = std::get_if<reloc::BindError>(&result))
      throw py::value_error(error->message);
    return std::get<reloc::CompactPlacement>(std::move(result));
  }
  reloc::CompactPlacement program_;
  reloc::torch_bridge::TensorChecks checks_;
};
} // namespace

void bindTorchPlacement(py::module_ &module) {
  py::class_<TorchPlacement>(module, "CompactPlacement")
      .def(py::init<const reloc::PlacementLayout &, int, size_t>())
      .def("execute", &TorchPlacement::execute);
}
