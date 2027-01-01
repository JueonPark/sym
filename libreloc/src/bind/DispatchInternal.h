// Static plan checks shared with the one-shot transfer entry points.
#ifndef RELOC_BIND_DISPATCHINTERNAL_H
#define RELOC_BIND_DISPATCHINTERNAL_H

#include "reloc/Dispatch.h"
#include "reloc/bind/Tensor.h"

namespace reloc::dispatch::group_detail {
template <typename Layout>
bool isDense(const Layout &view) {
  int64_t expected = 1;
  for (size_t k = view.extents.size(); k-- > 0;) {
    if (view.extents[k] != 1 && view.strides[k] != expected)
      return false;
    if (__builtin_mul_overflow(expected, view.extents[k], &expected))
      return false;
  }
  return true;
}

std::optional<TransferError> checkView(const typed::Program &,
                                       const BufferView &, bool isSource,
                                       TransferDirection);
std::optional<TransferError> checkLayout(const BoundPlan &, const TensorSpec &,
                                         const TensorSpec &, TransferDirection);
std::optional<TransferError> checkTyped(const DispatchTemplate &,
                                        const TensorSpec &, const TensorSpec &);
Report typedReport(const typed::Program &, TransferDirection,
                   const Selection &);
Report layoutReport(size_t inputBytes, size_t outputBytes, TransferDirection);
} // namespace reloc::dispatch::group_detail
#endif
