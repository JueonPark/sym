"""Exact layout transfers outside the numeric typed-stage vocabulary.

A dense identity is already one native copy. For transpose + contiguous,
move the dense physical tensor first and transpose on the receiving side.
No float conversion or reinterpretation as an index or signed byte.
"""
import torch
from .regions import Plan, transfer, value


TYPES = (torch.int32, torch.int64, torch.uint8, torch.bool)


def payload(node):
    if not isinstance(value(node), torch.Tensor) or value(node).dtype not in TYPES:
        return None
    materialized = transfer(node)
    if materialized is None:
        materialized = transfer(node, direction=("cuda", "cpu"))
    if (materialized is None or materialized.target != "contiguous"
            or len(materialized.args) != 1 or materialized.kwargs):
        return None
    transpose = materialized.args[0]
    if transpose.target not in ("transpose", torch.transpose, torch.ops.aten.transpose.int):
        return None
    if len(transpose.args) != 3:
        return None
    src, a, b = transpose.args
    x = value(src)
    if (not isinstance(x, torch.Tensor) or not x.is_contiguous()
            or type(a) is not int or type(b) is not int or not x.ndim
            or value(transpose).is_contiguous()):
        return None
    device = value(node).device

    def meta(t):
        return torch.empty(t.transpose(a, b).shape, device=device, dtype=t.dtype)

    def execute(t):
        # Storage size and addressability are checked by the Torch allocator.
        # copy_ handles tensor storage offsets and natural element alignment.
        compact = t.to(device)
        out = compact.transpose(a, b).contiguous()
        return out, "exact_payload", t.nbytes

    return Plan("exact_payload", (transpose, materialized, node), (src,), meta, execute)
