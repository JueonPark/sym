"""Linearize bounded CPU coordinates for wire-v2 indexed H2D."""
import math
from dataclasses import dataclass
from time import perf_counter_ns

import torch
from .artifact import UnsupportedRecipe
from .compat import dtype_name
from .recipe import Cast, IndexSelect, Recipe, TensorSpec
from .fx_transfer import transfer, value
from .fx_import import Candidate
from .symbolic import Const, dense_strides


def lookup(node):
    op = transfer(node)
    if op is None:
        return None, ()
    if op.target == "half" and not op.kwargs and len(op.args) == 1:
        return op.args[0], (op, node)
    return op, (node,)


def descriptor(shape, dtype):
    dims = tuple(map(Const, shape))
    return TensorSpec(dims, dense_strides(dims), Const(0), dtype_name(dtype))


def indexed(name, op, tail, source, index, coordinates, original, *, rows=False):
    x, ids, out = value(source), value(index), value(tail[-1])
    if not (isinstance(x, torch.Tensor) and isinstance(ids, torch.Tensor)
            and isinstance(out, torch.Tensor) and x.device.type == ids.device.type == "cpu"
            and x.layout == ids.layout == torch.strided
            and x.ndim == 2 and x.is_contiguous() and ids.is_contiguous()
            and x.dtype in (torch.float32, torch.float16) and ids.dtype == torch.long
            and all(type(d) is int and d > 0 for d in (*x.shape, *ids.shape, *out.shape))
            and out.dtype in (x.dtype, torch.half) and out.is_contiguous()):
        return None
    members = (op, *tail)
    if (any(n.next is not m for n, m in zip(members, members[1:]))
            or any(set(n.users) - set(members) for n in members[:-1])):
        return None
    shape, dtype, device = tuple(out.shape), out.dtype, out.device
    table_shape = tuple(x.shape) if rows else (x.numel(),)
    selected = (math.prod(shape[:-1]), shape[-1]) if rows else (math.prod(shape),)
    stages = [IndexSelect(descriptor((selected[0],), torch.long))]
    if dtype != x.dtype:
        stages.append(Cast("float16", "ieee_rne"))
    recipe = Recipe(descriptor(table_shape, x.dtype), tuple(stages),
                    descriptor(selected, dtype), "h2d")

    def fallback(table, idx):
        return original(table, idx).to(dtype).to(device)

    return Candidate(source.name, tail[-1].name, tuple(n.name for n in members),
                     recipe, (), (), fallback, device=device, index=index.name,
                     lookup=Lookup(name, shape, tuple(out.stride()), table_shape, coordinates))


@dataclass(frozen=True)
class Lookup:
    name: str
    shape: tuple
    strides: tuple
    table_shape: tuple
    coordinates: object

    def prepare(self, table, idx, diagnostics):
        start = perf_counter_ns()
        flat = self.coordinates(table, idx, self.shape)
        if flat is None:
            # Preserve the original operator's dimension-specific bounds errors.
            raise UnsupportedRecipe("invalid_index", self.name)
        diagnostics.increment("index_prepare_ns", perf_counter_ns() - start)
        diagnostics.increment("index_bytes", flat.nbytes)
        return table.view(self.table_shape), flat


def linear(axis, broadcast=False):
    def coordinates(x, index, shape):
        if torch.any((index < 0) | (index >= x.size(axis))):
            return None
        other = 1 - axis
        steps = 0 if broadcast and x.size(other) == 1 else x.stride(other)
        offsets = torch.arange(shape[other], device="cpu") * steps
        return (index * x.stride(axis) + offsets.unsqueeze(axis)).reshape(-1)
    return coordinates
