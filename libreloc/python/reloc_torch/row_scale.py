"""Recognize an exact FP32 row product followed by a single FP16 narrowing."""
from dataclasses import replace
import operator

import torch

from . import compat
from .fx_import import Candidate, _Reject, _extract, _safety
from .fx_transfer import upload
from .recipe import BindingParam, Cast, Dequantize, Recipe
from .symbolic import UnsupportedSymbolicExpr


def _method(node, name):
    return (isinstance(node, torch.fx.Node) and node.op == "call_method"
            and node.target == name and len(node.args) == 1 and not node.kwargs)


def _column(view):
    if not isinstance(view, torch.fx.Node) or not view.args:
        return False
    if view.op == "call_function" and view.target is operator.getitem:
        return not view.kwargs and view.args[1:] == ((slice(None), None),)
    if compat.fx_kind(view) != "unsqueeze":
        return False
    if len(view.args) == 2 and not view.kwargs:
        axis = view.args[1]
    elif len(view.args) == 1 and set(view.kwargs) == {"dim"}:
        axis = view.kwargs["dim"]
    else:
        return False
    return type(axis) is int and axis in (1, -1)


def candidates(gm, nodes, seen, exclusions):
    """Claim the entire arithmetic region before matching either copy alone."""
    normalized = {n.name: n for n in nodes}
    for half in gm.graph.nodes:
        if not _method(half, "half"):
            continue
        mul = half.args[0]
        if (not isinstance(mul, torch.fx.Node) or mul.op != "call_function"
                or mul.target not in (torch.mul, operator.mul) or mul.kwargs or len(mul.args) != 2):
            continue
        cast, view = mul.args
        if not _method(cast, "float") or not _column(view):
            continue
        codes, scales = cast.args[0], view.args[0]
        if not all(isinstance(n, torch.fx.Node) for n in (codes, scales)):
            continue
        members = [cast, view, mul, half]
        host = codes.op == scales.op == "placeholder"
        if host:
            if len(half.users) != 1:
                continue
            tail, = half.users
            if not tail.args or tail.args[0] is not half:
                continue
            members.append(tail)
            q, s = codes, scales
        else:
            if not codes.args or not scales.args:
                continue
            q, s = codes.args[0], scales.args[0]
            members.extend((codes, scales))
            tail = half
        if not all(isinstance(n, torch.fx.Node) and n.op == "placeholder" for n in (q, s)):
            continue
        a, b = (compat.graph_value(normalized[n.name]) for n in (q, s))
        if not (all(compat.is_tensor(t) and t.device.type == "cpu" and t.layout == torch.strided
                    and not (t.requires_grad and torch.is_grad_enabled()) for t in (a, b))
                and a.dtype == torch.int8 and a.ndim == 2 and b.dtype == torch.float32 and b.ndim == 1
                and not any(type(d) is int and d == 0 for d in a.shape)):
            continue
        if host:
            # The FP16 result type follows from the two literal cast methods,
            # even when symbolic_trace has no metadata for the multiplication.
            copy = upload(tail, torch.float16)
            if copy is None or copy[1]:
                continue
            mode = "host"
        else:
            copy = upload(codes, a.dtype)
            if copy is None or copy != upload(scales, b.dtype):
                continue
            mode = "nonblocking" if copy[1] else "blocking"
        members.sort()
        region = [normalized[n.name] for n in members]
        if (seen.intersection(region) or members[-1] is not tail
                or any(n.next is not m for n, m in zip(members, members[1:]))):
            continue
        try:
            _safety(nodes, normalized[q.name], region, parameters=(normalized[s.name],))
            ctx = compat.SymbolicContext.from_tensor(a)
            src = ctx.tensor_spec(a)
            if ctx.tensor_spec(b).shape != src.shape[:1]:
                continue
            original, bindings = _extract(gm, q, members, ctx, (s,))
        except (_Reject, UnsupportedSymbolicExpr):
            continue
        scale = BindingParam(s.name, "float32", src.shape[:1])
        ops = (Dequantize("float32", scale, None, 0, "affine"), Cast("float16", "ieee_rne"))
        recipe = Recipe(src, ops, replace(src, dtype="float16"), "h2d")
        names = tuple(n.name for n in members)
        seen.update(region)
        exclusions[:] = [e for e in exclusions if e.node not in names]
        yield Candidate(q.name, tail.name, names, recipe, ctx.sources, bindings, original,
                        device=copy[0], parameters=(s.name,), row_upload=mode)


def guard(mode, codes, scales, device):
    """The typed binder snapshots the CPU scales, so it needs a ready producer."""
    if (codes.device.type != "cpu" or codes.is_neg()
            or not compat.is_plain_tensor_or_parameter(scales)
            or scales.layout != torch.strided or scales.device.type != "cpu"
            or scales.dtype != torch.float32 or scales.is_neg()
            or scales.shape != codes.shape[:1] or scales.stride() != (1,)
            or scales.storage_offset()):
        return "row_scale_source"
    if mode == "host":
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return "row_scale_capture"
        if not torch.cuda.current_stream(device).query():
            return "row_scale_producer_pending"
        if mode == "nonblocking" and not (codes.is_pinned() and scales.is_pinned()):
            return "row_scale_pageable"
    return None


class RowUploads:
    """One asynchronous typed group per backend. Never block to make room."""

    _SCRATCH_BYTES = 64 << 20
    _RETAINED_BYTES = _SCRATCH_BYTES // 2

    def __init__(self, diagnostics):
        from threading import Lock
        from .resources import TransferResources

        self._lock = Lock()
        self._diagnostics = diagnostics
        self._resources = TransferResources(
            max_typed_retained_bytes=self._RETAINED_BYTES,
            max_typed_streams=1, max_typed_background_workers=0)
        self._pending = None
        self._closed = False

    def _retire(self, wait=False):
        if self._pending is not None:
            completion, group = self._pending
            if wait:
                completion.wait()
            elif not completion.query():
                return False
            self._pending = None
            self._diagnostics.record_row_group(group.report)
        return True

    def poll(self):
        with self._lock:
            self._retire()

    def close(self):
        with self._lock:
            self._closed = True
            try:
                self._retire(wait=True)
            finally:
                self._resources.close()

    def submit(self, compiled, codes, scales, device):
        from .artifact import UnsupportedRecipe
        from .dispatch import prepare_typed_transfer
        from .group import prepare_transfer_group, _execute_transfer_group

        with self._lock:
            if self._closed:
                raise RuntimeError("row upload backend is closed")
            if not self._retire():
                raise UnsupportedRecipe("row_scale_busy", "previous upload still in flight")
            # ScratchBackend can round up or reuse a larger wire buffer
            # within its retention limit. Above that limit it allocates
            # exactly the requested bytes. Leave room for both FP32 vectors
            # (pinned staging and device) before submitting any copies.
            wire_capacity = max(codes.nbytes, self._RETAINED_BYTES)
            if wire_capacity + 2 * scales.nbytes > self._SCRATCH_BYTES:
                raise UnsupportedRecipe("row_scale_scratch", "group scratch budget exceeded")
            param, = compiled.parameters
            # Keep INT8 on the wire. The native selector must qualify both
            # ordered stages on CUDA, including the zero point and row axis.
            request = prepare_typed_transfer(
                compiled, codes.detach(), device, parameters={param.name: scales},
                threads=1, implementation="cpu_stages_cuda_stages@0")
            group = prepare_transfer_group((request,))
            # The group allocates the result on this stream. The native
            # completion retains the owners and orders its queue after it.
            completion, outputs, _ = _execute_transfer_group(
                group, resources=self._resources, gather_threads=1, pinning="pinned",
                max_scratch_bytes=self._SCRATCH_BYTES, submit=True)
            self._pending = completion, group.native
            completion.wait_stream(compat.cuda_stream_handle(device))
            self._diagnostics.increment("runtime_executions")
            self._diagnostics.record_execution("native", fx_region=True)
            return outputs[0]
