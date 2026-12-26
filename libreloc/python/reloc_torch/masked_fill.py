"""Admission and blocking host execution for a static masked fill (wire v4)."""
from dataclasses import dataclass
import hashlib
import json

from . import compat
from .artifact import UnsupportedRecipe, _validate_base
from .recipe import MaskedFillRecipe


@dataclass(frozen=True)
class MaskedFillArtifact:
    recipe: MaskedFillRecipe
    plan: bytes
    manifest: dict
    program: object


def admit_masked_fill(recipe, mlir, plan, manifest):
    import pyreloc

    try:
        _validate_base(manifest, (11, 4))
        shape = [d.value for d in recipe.source.shape]
        mask = list(recipe.mask_shape)
        strides = list(recipe.mask_strides)
        expected = dict(schema_version=11, wire_version=4, status='ok', plan_count=1,
                        compiler=manifest['compiler'], shape=shape, dtype=recipe.source.dtype,
                        mask_shape=mask, mask_device='cpu', mask_dtype='bool', mask_strides=strides,
                        fill_bits=recipe.fill_bits, input_sha256=hashlib.sha256(mlir).hexdigest(),
                        plan_sha256=hashlib.sha256(plan).hexdigest())
        if json.dumps(manifest, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise RuntimeError('masked fill manifest mismatch')
        program = pyreloc.load_masked_fill_plan(plan)
        if (program.shape != shape or program.mask_shape != mask or program.mask_strides != strides
                or program.fill_bits != recipe.fill_bits
                or program.bitwidth != {'float16': 16, 'float32': 32}[recipe.source.dtype]):
            raise RuntimeError('masked fill plan mismatch')
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, pyreloc.DecodeError) as error:
        raise UnsupportedRecipe('invalid_artifact', str(error)) from error
    return MaskedFillArtifact(recipe, plan, manifest, program)


def execute_masked_fill(entry, src, mask, device):
    import pyreloc
    import torch
    from .runtime import _fallback, source_reason, suspend_interception
    from .transport import _storage_view

    if entry.closed:
        raise RuntimeError('masked fill entry is closed')
    artifact = entry.compiled
    with suspend_interception():
        reason = source_reason(src)
        if (reason or src.device.type != 'cpu' or src.is_neg() or
                src.dtype != getattr(torch, artifact.recipe.source.dtype) or
                list(src.shape) != artifact.program.shape):
            return _fallback(entry, src, (), reason or 'masked_fill_source', parameters=(mask,))
        if (not compat.is_plain_tensor_or_parameter(mask) or mask.device.type != 'cpu' or
                mask.dtype != torch.bool or mask.layout != torch.strided or mask.is_neg() or
                tuple(mask.shape) != artifact.recipe.mask_shape or mask.storage_offset() != 0 or
                not mask.is_contiguous()):
            return _fallback(entry, src, (), 'masked_fill_mask', parameters=(mask,))

        # The native program owns this invocation's compact snapshot. Never
        # retain it in the artifact cache or expand it to the payload shape.
        program = artifact.program.bind(mask.detach().numpy().tobytes())
        out = torch.empty(src.shape, dtype=src.dtype, device=device)
        request = pyreloc.prepare_dispatch(program, _storage_view(src, 'host', -1),
                                           _storage_view(out, 'cuda', out.device.index), 'h2d')
        resources = entry.runtime._prepared_resources()
        options = dict(entry.runtime._transfer_options)
        pool = options.get('gather_pool')
        # For small row broadcasts, worker synchronization and multiple
        # uploads cost more than the contiguous copy/fill loop.
        small_rows = src.nbytes <= (1 << 20) and not artifact.program.mask_strides[-1]
        default_threads = 1 if small_rows else 8
        options.setdefault('gather_threads', pool.threads if pool is not None else default_threads)
        report = pyreloc.execute_dispatch(
            request, caller_stream=compat.cuda_stream_handle(out.device), owners=(src, out),
            resources=None if resources is None else resources.native_typed, **options)
        entry.diagnostics.increment('runtime_executions')
        entry.diagnostics.increment('masked_fill_mask_bytes', mask.nbytes)
        entry.diagnostics.record_dispatch(report)
        entry.diagnostics.record_execution('native', fx_region=entry.fx_region)
        return out
