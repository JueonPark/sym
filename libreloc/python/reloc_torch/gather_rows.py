"""Linearize bounded CPU coordinates for wire-v2 indexed H2D."""
import math
from time import perf_counter_ns

import torch
from .artifact import UnsupportedRecipe
from .compat import dtype_name
from .recipe import Cast, IndexSelect, Recipe, TensorSpec
from .regions import Plan, transfer, value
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
            and x.device.type == ids.device.type == "cpu"
            and x.ndim == 2 and x.is_contiguous() and ids.is_contiguous()
            and x.dtype in (torch.float32, torch.float16) and ids.dtype == torch.long
            and all(type(d) is int and d > 0 for d in (*x.shape, *out.shape))
            and out.dtype in (x.dtype, torch.half) and out.is_contiguous()):
        return None
    shape, dtype, device = tuple(out.shape), out.dtype, out.device
    table_shape = tuple(x.shape) if rows else (x.numel(),)
    selected = (math.prod(shape[:-1]), shape[-1]) if rows else (math.prod(shape),)
    stages = [IndexSelect(descriptor((selected[0],), torch.long))]
    if dtype != x.dtype:
        stages.append(Cast("float16", "ieee_rne"))
    recipe = Recipe(descriptor(table_shape, x.dtype), tuple(stages),
                    descriptor(selected, dtype), "h2d")

    def meta(table, idx):
        return torch.empty(shape, device=device, dtype=dtype)

    def execute(runtime, compiled, diagnostics, table, idx):
        start = perf_counter_ns()
        flat = coordinates(table, idx, shape)
        if flat is None:
            # Native bounds errors must survive even if linearization would
            # otherwise land in the next row.
            return original(table, idx).to(dtype).to(device), "invalid_index", None
        try:
            call = runtime.preflight(compiled, table.reshape(table_shape), device, index=flat)
        except UnsupportedRecipe as error:
            return original(table, idx).to(dtype).to(device), error.reason, None
        diagnostics.increment("index_prepare_ns", perf_counter_ns() - start)
        diagnostics.increment("index_bytes", flat.nbytes)
        result = runtime.execute(call)
        # Prepared execution reports its own native counters through backend.stats.
        impl = call.report["implementation"] if call.report is not None else "prepared"
        return result.view(shape), name + "/" + impl, result.nbytes

    return Plan(name, (op, *tail), (source, index), meta, execute, recipe=recipe)


def linear(axis, broadcast=False):
    def coordinates(x, index, shape):
        if torch.any((index < 0) | (index >= x.size(axis))):
            return None
        other = 1 - axis
        steps = 0 if broadcast and x.size(other) == 1 else x.stride(other)
        offsets = torch.arange(shape[other], device="cpu") * steps
        return (index * x.stride(axis) + offsets.unsqueeze(axis)).reshape(-1)
    return coordinates


def gather(node):
    op, tail = lookup(node)
    if (op is None or op.target not in (torch.gather, "gather", torch.ops.aten.gather.default)
            or len(op.args) != 3 or op.kwargs.keys() - {"sparse_grad"}
            or op.kwargs.get("sparse_grad", False) is not False):
        return None
    src, dim, idx = op.args
    if type(dim) is not int or not -2 <= dim < 2 or value(idx) is None or value(idx).ndim != 2:
        return None
    return indexed("gather_rows", op, tail, src, idx, linear(dim % 2),
                   lambda x, i: torch.gather(x, dim, i))
