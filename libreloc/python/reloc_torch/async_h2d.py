"""Admission and current-stream execution of wire-v6 pinned uploads."""
from dataclasses import dataclass
import hashlib
import json
import math
from threading import Lock

from .artifact import UnsupportedRecipe, _validate_base
from .recipe import AsyncH2DRecipe
from .storage import ELEMENT_BYTES


@dataclass(frozen=True)
class AsyncH2DArtifact:
    recipe: AsyncH2DRecipe
    plan: bytes
    manifest: dict
    program: object


def admit(recipe, mlir, plan, manifest):
    import pyreloc

    try:
        _validate_base(manifest, (13, 6))
        size = math.prod(recipe.shape) * ELEMENT_BYTES[recipe.dtype]
        expected = dict(schema_version=13, wire_version=6, status='ok', plan_count=1,
                        compiler=manifest['compiler'], shape=list(recipe.shape), dtype=recipe.dtype,
                        bytes=size, pinned=True, current_stream=True, retain_until_complete=True,
                        input_sha256=hashlib.sha256(mlir).hexdigest(),
                        plan_sha256=hashlib.sha256(plan).hexdigest())
        if json.dumps(manifest, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError('async H2D manifest mismatch')
        program = pyreloc.load_async_h2d_plan(plan)
        if (tuple(program.shape) != recipe.shape or program.bytes != size or
                program.dtype != recipe.dtype):
            raise ValueError('async H2D plan mismatch')
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, pyreloc.DecodeError) as error:
        raise UnsupportedRecipe('invalid_artifact', str(error)) from error
    return AsyncH2DArtifact(recipe, plan, manifest, program)


class PendingUploads:
    """Bound outstanding storage leases across all graphs of one backend."""

    def __init__(self):
        self._lock = Lock()
        self._pending = []
        self._closed = False

    def submit(self, program, src, device):
        import torch
        from .transport import _storage_view

        with self._lock:
            if self._closed:
                raise RuntimeError('async H2D backend is closed')
            self._pending = [item for item in self._pending if not item.done()]
            if len(self._pending) >= 16:
                return None
            out = torch.empty(src.shape, dtype=src.dtype, device=device)
            stream = torch.cuda.current_stream(device)
            # The fresh CUDA allocation belongs to the submission stream,
            # so its allocator already orders reuse after DMA. Only the
            # pinned input needs a storage owner independent of its tensor.
            # Errors after submit must never replay .to().
            pending = program.submit(_storage_view(src, 'host', -1),
                                     _storage_view(out, 'cuda', out.device.index),
                                     stream.cuda_stream, src.untyped_storage())
            self._pending.append(pending)
            return out

    def close(self):
        with self._lock:
            self._closed = True
            pending, self._pending = self._pending, []
        for item in pending:
            item.wait()


def execute(entry, src, device):
    import torch
    from .runtime import _fallback, source_reason, suspend_interception

    if entry.closed:
        raise RuntimeError('async H2D entry is closed')
    artifact = entry.compiled
    recipe = artifact.recipe
    with suspend_interception():
        reason = source_reason(src)
        if (reason or src.device.type != 'cpu' or src.is_neg() or
                src.dtype != getattr(torch, recipe.dtype) or tuple(src.shape) != recipe.shape or
                tuple(src.stride()) != tuple(math.prod(recipe.shape[i + 1:]) for i in range(src.ndim))):
            return _fallback(entry, src, (), reason or 'async_h2d_source')
        with torch.cuda.device(device):
            if not src.is_pinned():
                return _fallback(entry, src, (), 'async_h2d_pageable')
            if torch.cuda.is_current_stream_capturing():
                return _fallback(entry, src, (), 'async_h2d_capture')
            out = entry.uploads.submit(artifact.program, src, device)
            if out is None:
                return _fallback(entry, src, (), 'async_h2d_limit')
            entry.diagnostics.record_async_h2d(artifact.program.bytes)
            return out
