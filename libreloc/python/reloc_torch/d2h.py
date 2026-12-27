"""Select a transfer boundary for a verified wire-v5 byte conversion."""
from dataclasses import dataclass
import hashlib
import json
import math
import struct

from .artifact import UnsupportedRecipe, _validate_base
from .recipe import D2HByteRecipe

STAGES = ('widen_f32', 'clamp_unit', 'scale', 'round_even', 'to_uint8')


@dataclass(frozen=True)
class D2HArtifact:
    recipe: D2HByteRecipe
    plan: bytes
    manifest: dict
    cuts: tuple[int, ...]


def admit(recipe, mlir, plan, manifest):
    """Cross-check every field before the decoded cuts can drive selection."""
    try:
        _validate_base(manifest, (12, 5))
        magic, version, symbols, scale, original, rank, *cuts = struct.unpack_from('<4s11I', plan)
        if (magic != b'RPLN' or version != 5 or symbols or rank != len(recipe.shape)
                or cuts != list(range(6)) or len(plan) != 48 + rank * 8):
            raise ValueError('invalid D2H plan header or cuts')
        shape = struct.unpack_from(f'<{rank}q', plan, 48)
        decoded = D2HByteRecipe(shape, scale, original)
        expected = dict(schema_version=12, wire_version=5, compiler=manifest['compiler'], status='ok',
                        plan_count=1, shape=list(shape), stages=list(STAGES), cuts=cuts,
                        scale=scale, original_cut=original, input_sha256=hashlib.sha256(mlir).hexdigest(),
                        plan_sha256=hashlib.sha256(plan).hexdigest())
        if recipe != decoded or json.dumps(expected, sort_keys=True) != json.dumps(manifest, sort_keys=True):
            raise ValueError('D2H manifest or recipe mismatch')
    except (struct.error, RuntimeError, KeyError, AttributeError, TypeError, ValueError) as error:
        raise UnsupportedRecipe('invalid_artifact', str(error)) from error
    return D2HArtifact(decoded, plan, manifest, tuple(cuts))


@dataclass(frozen=True)
class D2HPolicy:
    """Per-invocation scratch budgets. force_cut is a measurement control."""
    max_device_bytes: int = 256 << 20
    max_pinned_bytes: int = 0
    force_cut: int | None = None
    allow_triton: bool = True

    def __post_init__(self):
        for n in (self.max_device_bytes, self.max_pinned_bytes):
            if type(n) is not int or n < 0:
                raise ValueError('expected nonnegative byte limits')
        if self.force_cut is not None and (type(self.force_cut) is not int or not 0 <= self.force_cut <= 5):
            raise ValueError('force_cut must be a boundary from 0 to 5')
        if type(self.allow_triton) is not bool:
            raise TypeError('allow_triton must be boolean')


def triton_available():
    try:
        from . import _rgb8
        return callable(_rgb8.pack)
    except ImportError:
        return False


def choose(artifact, policy, *, triton, pinning='auto', min_pinned_bytes=None):
    """Score in microseconds using nominal bandwidths (bytes/us) and fixed launch costs.

    CPU and GPU pointwise passes reuse the widened allocation in place.
    A pinned byte download needs an additional copy to the pageable result.
    """
    n = math.prod(artifact.recipe.shape)
    rows = []
    for cut in artifact.cuts:
        dtype, width = (('float16', 2) if cut == 0 else
                        ('uint8', 1) if cut == 5 else ('float32', 4))
        for fused in ([False, True] if cut == 5 else [False]):
            scratch = n if fused else (0 if cut == 0 else (5 if cut == 5 else 4) * n)
            for pinned in (False, True):
                wire = n * width
                locked = wire if pinned else 0
                reason = None
                if scratch > policy.max_device_bytes:
                    reason = 'device_scratch'
                elif locked > policy.max_pinned_bytes:
                    reason = 'pinned_budget'
                elif ((pinned and pinning == 'pageable') or (not pinned and pinning == 'pinned') or
                      (pinned and pinning == 'auto' and wire < (min_pinned_bytes or 0))):
                    reason = 'pinning_policy'
                elif fused and (not policy.allow_triton or not triton):
                    reason = 'triton_unavailable'
                elif fused and n >= 2**31:
                    reason = 'kernel_index_range'
                elif policy.force_cut is not None and cut != policy.force_cut:
                    reason = 'forced_other_cut'
                # Approximate read + write traffic for each FP32 pass.
                traffic = (6, 8, 8, 8, 5)
                gpu = 4 + 3 * n / 400000 if fused else 4 * cut + sum(traffic[:cut]) * n / 400000
                cpu = 3 * (5 - cut) + sum(traffic[cut:]) * n / 40000
                transfer = wire / (24000 if pinned else 14000)
                if pinned and cut == 5:
                    cpu += 2 * n / 40000
                alloc = 2 * (1 + (cut > 0) + (cut == 5 and not fused) + (cut < 5) +
                             (cut == 0) + (pinned and cut == 5)) + 5 * pinned
                rows.append(dict(cut=cut, wire_dtype=dtype, expected_bytes=wire,
                                 device_bytes=scratch, pinned_bytes=locked, reason=reason,
                                 implementation='triton_pack' if fused else 'torch_stages',
                                 kernel_origin='selected', compute_us=gpu + cpu, transfer_us=transfer,
                                 allocation_us=alloc, estimated_us=transfer + gpu + cpu + alloc))
    selected = min((r for r in rows if r['reason'] is None),
                   key=lambda r: r['estimated_us'], default=None)
    return selected, rows


def _stage(x, stage, scale):
    import torch

    if stage == 'widen_f32':
        return x.float()
    if stage == 'clamp_unit':
        return x.clamp_(0, 1)
    if stage == 'scale':
        return x.mul_(scale)
    if stage == 'round_even':
        return x.round_()
    if stage == 'to_uint8':
        return x.to(torch.uint8)
    raise RuntimeError('unexpected D2H stage')


def execute(entry, x):
    import torch
    from .runtime import _fallback, source_reason, suspend_interception

    if entry.closed:
        raise RuntimeError('D2H entry is closed')
    a = entry.compiled
    with suspend_interception():
        reason = source_reason(x)
        if (reason or x.device.type != 'cuda' or x.dtype != torch.float16 or x.is_neg()
                or tuple(x.shape) != a.recipe.shape or x.data_ptr() % 2):
            return _fallback(entry, x, (), reason or 'd2h_source')
        # Contiguity alone leaves singleton strides unconstrained.
        if 1 in a.recipe.shape:
            stride = 1
            for size, actual in zip(reversed(a.recipe.shape), reversed(x.stride())):
                if actual != stride:
                    return _fallback(entry, x, (), 'source_layout')
                stride *= size
        row = entry.d2h_selection
        cut = row['cut']
        with torch.cuda.device(x.device):
            if row['implementation'] == 'triton_pack':
                from ._rgb8 import pack
                wire = pack(torch, x, a.recipe.scale)
            else:
                wire = x
                for stage in STAGES[:cut]:
                    wire = _stage(wire, stage, a.recipe.scale)
            if wire.nbytes != row['expected_bytes'] or wire.dtype != getattr(torch, row['wire_dtype']):
                raise RuntimeError('D2H wire descriptor mismatch')
            pinned = bool(row['pinned_bytes'])
            host = torch.empty(x.shape, device='cpu', dtype=wire.dtype, pin_memory=pinned)
            host.copy_(wire, non_blocking=False)
            if pinned and cut == 5:
                host = torch.empty_like(host, pin_memory=False).copy_(host)
            for stage in STAGES[cut:]:
                host = _stage(host, stage, a.recipe.scale)
        entry.diagnostics.record_d2h(row, wire.nbytes)
        return host
