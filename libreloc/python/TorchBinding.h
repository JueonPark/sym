//===- TorchBinding.h - check live tensor bindings -------------*- C++ -*-===//
#ifndef RELOC_PYTHON_TORCHBINDING_H
#define RELOC_PYTHON_TORCHBINDING_H

#include "reloc/runtime/Storage.h"

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>

namespace reloc::torch_bridge {

inline StorageBinding storageOf(const at::Tensor &tensor, const char *what) {
  if (tensor.is_neg() || tensor.is_conj())
    throw pybind11::value_error(std::string(what) +
                                " must have physical values");
  size_t offset;
  if (tensor.storage_offset() < 0 ||
      __builtin_mul_overflow(tensor.storage_offset(), tensor.element_size(),
                             &offset))
    throw pybind11::value_error(std::string(what) +
                                " storage offset overflows");
  const auto &storage = tensor.storage();
  auto base = reinterpret_cast<uintptr_t>(storage.data());
  if ((tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong) &&
      base % tensor.element_size())
    throw pybind11::value_error(std::string(what) + " has unaligned storage");
  return {base, storage.nbytes(), offset};
}

/// Resolve Python classes once, under the GIL. Compare actual ATen metadata
/// before returning storage, even on the very first submission.
class TensorChecks {
public:
  TensorChecks() {
    auto torch = pybind11::module_::import("torch");
    tensorType_ = torch.attr("Tensor");
    parameterType_ = torch.attr("nn").attr("Parameter");
  }

  StorageBinding checked(const pybind11::handle &object, const TensorSpec &spec,
                         at::ScalarType dtype, const char *what,
                         bool allowGrad = false) const {
    auto *type = reinterpret_cast<PyObject *>(Py_TYPE(object.ptr()));
    if ((type != tensorType_.ptr() && type != parameterType_.ptr()) ||
        !THPVariable_Check(object.ptr()))
      throw pybind11::type_error(std::string(what) +
                                 " must be a plain inference tensor");
    const auto &tensor = THPVariable_Unpack(object.ptr());
    if ((!allowGrad && tensor.requires_grad()) || tensor.is_nested() ||
        tensor.layout() != at::kStrided)
      throw pybind11::value_error(std::string(what) +
                                  " must be a plain inference tensor");
    const auto &layout = spec.layout();
    if ((!tensor.is_cuda() && !tensor.device().is_cpu()) ||
        (tensor.is_cuda() ? tensor.get_device() : -1) != layout.device ||
        tensor.scalar_type() != dtype ||
        tensor.element_size() != layout.elementSize ||
        !tensor.sizes().equals(layout.extents) ||
        !tensor.strides().equals(layout.strides))
      throw pybind11::value_error(std::string(what) +
                                  " metadata differs from prepared program");
    return storageOf(tensor, what);
  }

private:
  pybind11::object tensorType_, parameterType_;
};

} // namespace reloc::torch_bridge
#endif
