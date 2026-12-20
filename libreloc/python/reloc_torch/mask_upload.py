"""Place out-of-place scalar masked fill on fresh CUDA transfer storage."""
import math
import torch
from .regions import Plan, transfer, value


def mask(node):
    op = transfer(node)
    if (op is None or op.target not in ("masked_fill", torch.masked_fill,
                                        torch.ops.aten.masked_fill.Scalar)
            or len(op.args) != 3 or op.kwargs):
        return None
    src, predicate, fill = op.args
    x, m = value(src), value(predicate)
    if not (isinstance(x, torch.Tensor) and isinstance(m, torch.Tensor)
            and x.device.type == m.device.type == "cpu"
            and m.dtype == torch.bool and x.dtype in (torch.float16, torch.float32)
            and x.is_contiguous() and type(fill) in (float, int)
            and all(type(d) is int for d in (*x.shape, *m.shape))
            and x.shape == value(op).shape and value(op).is_contiguous()):
        return None
    if type(fill) is int and abs(fill) > torch.finfo(x.dtype).max:
        return None
    if type(fill) is float and math.isfinite(fill) and abs(fill) > torch.finfo(x.dtype).max:
        return None
    device = value(node).device

    def meta(t, pred):
        return torch.empty(t.shape, dtype=t.dtype, device=device)

    def execute(t, pred):
        out = meta(t, pred).copy_(t)
        out.masked_fill_(pred.to(device), fill)
        return out, "mask_upload", t.nbytes + pred.nbytes

    return Plan("mask_upload", (op, node), (src, predicate), meta, execute)
