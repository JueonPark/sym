"""Move singleton storage first, then fill the dense result by broadcasting."""
import torch
from .regions import Plan, transfer, value


def broadcast(node):
    view = transfer(node)
    if view is None or view.target not in (
        "expand", "expand_as", torch.broadcast_to, torch.ops.aten.expand.default,
        torch.ops.aten.expand_as.default, torch.ops.aten.broadcast_to.default
    ):
        return None
    src = view.args[0]
    x, result = value(src), value(node)
    if (not isinstance(x, torch.Tensor) or not x.is_contiguous() or not result.is_contiguous()
            or any(type(d) is not int for d in result.shape)):
        return None
    shape, device = tuple(result.shape), result.device

    if 0 in shape or tuple(result.stride()) != tuple(torch.empty(shape, device="meta").stride()):
        return None

    def meta(t):
        return torch.empty(shape, device=device, dtype=t.dtype)

    def execute(t):
        compact = t.to(device)
        return meta(t).copy_(compact.expand(shape)), "broadcast_read", t.nbytes

    return Plan("broadcast_read", (view, node), (src,), meta, execute)
