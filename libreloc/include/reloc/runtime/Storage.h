//===- Storage.h - validate live storage against bound spans ----*- C++ -*-===//
#ifndef RELOC_RUNTIME_STORAGE_H
#define RELOC_RUNTIME_STORAGE_H

#include "reloc/bind/Tensor.h"

namespace reloc {

/// Allocation information only. The adapter checks the actual tensor metadata
/// against the same spec and retains the owners through completion.
struct StorageBinding {
  uintptr_t base = 0;
  size_t capacityBytes = 0, offsetBytes = 0;
};

/// One validation pass per invocation. Reads can overlap. Writes must be
/// disjoint from all other operands in their address space. Commit storage
/// to the executor only after all inputs and outputs have been accepted.
class StorageChecks {
public:
  explicit StorageChecks(size_t count) { intervals_.reserve(count); }
  std::optional<TransferError> input(const TensorSpec &spec,
                                     StorageBinding live) {
    return add(spec, live, false);
  }
  std::optional<TransferError> output(const TensorSpec &spec,
                                      StorageBinding live) {
    return add(spec, live, true);
  }

private:
  struct Interval {
    uintptr_t begin, end;
    MemoryKind kind;
    int device;
    bool write;
  };
  std::vector<Interval> intervals_;
  std::optional<TransferError> add(const TensorSpec &, StorageBinding, bool);
};

} // namespace reloc
#endif
