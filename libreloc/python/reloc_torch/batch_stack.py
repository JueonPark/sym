"""Place static padded CPU images into disjoint slices of a fresh CUDA batch."""
import torch
from .regions import Plan, transfer, value


def sequence(node, targets):
    if (node.target not in targets or not node.args or node.kwargs.keys() - {"dim"}
            or not isinstance(node.args[0], (tuple, list)) or not node.args[0]):
        return None
    out = value(node)
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    if not (isinstance(out, torch.Tensor) and out.is_cuda and out.is_contiguous()
            and all(type(d) is int for d in out.shape) and type(dim) is int
            and -out.ndim <= dim < out.ndim):
        return None
    return tuple(node.args[0]), dim % out.ndim, tuple(out.shape), out.device, out.dtype


def stack(node):
    spec = sequence(node, (torch.stack, torch.ops.aten.stack.default))
    if not spec:
        return None
    parts, dim, shape, device, dtype = spec
    inputs, members, slots = [], [node], []
    for part in parts:
        if not isinstance(part, torch.fx.Node):
            return None
        widths, fill = (), 0
        if part.target in (torch.nn.functional.pad, torch._C._nn.pad):
            args = part.args
            mode = args[2] if len(args) > 2 else part.kwargs.get("mode", "constant")
            fill = args[3] if len(args) > 3 else part.kwargs.get("value")
            fill = 0 if fill is None else fill
            widths = args[1] if len(args) > 1 else part.kwargs["pad"]
            if (mode != "constant" or type(fill) not in (float, int)
                    or any(type(w) is not int or w < 0 for w in widths)):
                return None
            members.append(part)
            part = args[0]
        src = transfer(part)
        if src is None or value(src).dtype != dtype or value(part).device != device:
            return None
        inputs.append(src)
        members.append(part)
        slots.append((tuple(widths), fill))

    def meta(*xs):
        return torch.empty(shape, device=device, dtype=dtype)

    def execute(*xs):
        out = meta(*xs)
        for i, (x, (widths, fill)) in enumerate(zip(xs, slots)):
            slot = out.select(dim, i)
            if any(widths):
                slot.fill_(fill)
                for j, lo in enumerate(widths[::2]):
                    slot = slot.narrow(-1-j, lo, x.size(-1-j))
            slot.copy_(x)
        return out, "batch_stack", sum(x.nbytes for x in xs)

    return Plan("batch_stack", tuple(members), tuple(inputs), meta, execute)
