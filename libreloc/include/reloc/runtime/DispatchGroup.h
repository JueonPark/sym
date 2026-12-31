//===- DispatchGroup.h - create a slot for a bound group --------*- C++ -*-===//
#ifndef RELOC_RUNTIME_DISPATCHGROUP_H
#define RELOC_RUNTIME_DISPATCHGROUP_H

#include "reloc/bind/DispatchGroup.h"

namespace reloc::dispatch {

/// Each in-flight submission needs its own slot. The caller serializes access
/// to a slot and retains all buffer owners until its completion is settled.
/// Reuse healthy retired slots with rebindDispatchGroup (reloc/Dispatch.h).
std::variant<GroupRequest, TransferError>
makeDispatchSlot(GroupSpec spec, const std::vector<GroupBinding> &bindings);

} // namespace reloc::dispatch
#endif
