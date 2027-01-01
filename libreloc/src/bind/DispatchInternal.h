// Static plan checks shared with the one-shot transfer entry points.
#ifndef RELOC_BIND_DISPATCHINTERNAL_H
#define RELOC_BIND_DISPATCHINTERNAL_H

#include "reloc/Dispatch.h"
#include "reloc/bind/Tensor.h"

namespace reloc::dispatch::group_detail {
std::optional<TransferError> checkLayout(const BoundPlan &, const TensorSpec &,
                                         const TensorSpec &, TransferDirection);
std::optional<TransferError> checkTyped(const DispatchTemplate &,
                                        const TensorSpec &, const TensorSpec &);
Report typedReport(const typed::Program &, TransferDirection,
                   const Selection &);
Report layoutReport(size_t inputBytes, size_t outputBytes, TransferDirection);
} // namespace reloc::dispatch::group_detail
#endif
