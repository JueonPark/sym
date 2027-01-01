//===- DispatchGroup.h - bind an ordered group without storage --*- C++ -*-===//
#ifndef RELOC_BIND_DISPATCHGROUP_H
#define RELOC_BIND_DISPATCHGROUP_H

#include "reloc/Dispatch.h"
#include "reloc/bind/Tensor.h"

namespace reloc::dispatch {

struct GroupMember {
  std::variant<DispatchTemplate, BoundPlan> plan;
  TensorLayout source, destination;
  TransferDirection direction = TransferDirection::HostToDevice;
};

/// One immutable specialization, shared by all of its execution slots.
/// Typed steps own the selected row and its parameter snapshots.
class BoundGroup {
public:
  struct TypedStep {
    typed::Program program;
    Implementation selected;
  };
  struct Step {
    std::variant<TypedStep, BoundPlan> operation;
    TransferDirection direction;
    TensorSpec source, destination;
    Report initialReport;
  };

  size_t size() const { return steps_.size(); }
  const Step &operator[](size_t i) const { return steps_[i]; }
  int device() const { return device_; }
  uint64_t outputBytes() const { return outputBytes_; }

private:
  friend std::variant<GroupSpec, TransferError>
      bindDispatchGroup(std::vector<GroupMember>);
  BoundGroup() = default;
  std::vector<Step> steps_;
  int device_ = -1;
  uint64_t outputBytes_ = 0;
};

std::variant<GroupSpec, TransferError>
bindDispatchGroup(std::vector<GroupMember> members);

} // namespace reloc::dispatch
#endif
