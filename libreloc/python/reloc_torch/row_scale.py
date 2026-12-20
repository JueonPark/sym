"""Map the contiguous inference row-scale idiom to the C1 typed recipe."""
import operator

import torch

from . import compat
from .fx_import import Candidate, _extract
from .recipe import BindingParam, Cast, Dequantize, Recipe
from .fx_transfer import transfer, value
from .symbolic import UnsupportedSymbolicExpr


def _method(node, name):
    return isinstance(node, torch.fx.Node) and node.op == "call_method" and node.target == name


def _host(node):
    for async_copy in (False, True):
        src = transfer(node, nonblocking=async_copy)
        if src is not None:
            return src
    return None


def candidates(gm):
    for tail in gm.graph.nodes:
        host_result = transfer(tail)
        half = host_result if host_result is not None else tail
        if not _method(half, "half") or half.kwargs or len(half.args) != 1:
            continue
        mul = half.args[0]
        if not isinstance(mul, torch.fx.Node) or value(half) is None:
            continue
        if mul.target not in (torch.mul, operator.mul) or mul.kwargs or len(mul.args) != 2:
            continue
        cast, view = mul.args
        if not _method(cast, "float") or len(cast.args) != 1 or cast.kwargs or not isinstance(view, torch.fx.Node):
            continue
        if not ((view.target == operator.getitem and len(view.args) == 2 and view.args[1] == (slice(None), None))
                or (compat.fx_kind(view) == "unsqueeze" and view.args[1:] in ((1,), (-1,)))):
            continue
        q, s = cast.args[0], view.args[0]
        members = [cast, view, mul, half]
        if host_result is None:
            members.extend((q, s))
            q, s = _host(q), _host(s)
        else:
            members.append(tail)
        a, b = value(q), value(s)
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and q.op == s.op == "placeholder" and a.device.type == b.device.type == "cpu"
                and a.dtype == torch.int8 and a.ndim == 2 and b.dtype == torch.float32 and b.ndim == 1
                and isinstance(value(view), torch.Tensor) and isinstance(value(cast), torch.Tensor)
                and isinstance(value(tail), torch.Tensor) and value(tail).device.type == "cuda"
                and value(view).device == value(cast).device):
            continue
        members.sort()
        if (any(n.next is not m for n, m in zip(members, members[1:]))
                or any(set(n.users) - set(members) for n in members[:-1])):
            continue
        try:
            ctx = compat.SymbolicContext.from_tensor(a)
            src = ctx.tensor_spec(a)
            if ctx.expression(b.shape[0]) != src.shape[0]:
                continue
            dest = ctx.tensor_spec(value(tail))
        except UnsupportedSymbolicExpr:
            continue
        scale = BindingParam(s.name, "float32", src.shape[:1])
        ops = (Dequantize("float32", scale, None, 0, "affine"), Cast("float16", "ieee_rne"))
        original, bindings = _extract(gm, q, members, ctx, (s,))
        yield Candidate(q.name, tail.name, tuple(n.name for n in members),
                        Recipe(src, ops, dest, "h2d"), ctx.sources, bindings, original,
                        device=value(tail).device, parameters=(s.name,))
