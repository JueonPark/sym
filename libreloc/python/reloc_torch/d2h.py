"""Select a transfer boundary for a verified wire-v5 byte conversion."""
from dataclasses import dataclass, field
import hashlib
import json

from .artifact import UnsupportedRecipe, _validate_base
from .recipe import D2HByteRecipe

_U64_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class D2HArtifact:
    recipe: D2HByteRecipe
    plan: bytes
    manifest: dict
    cuts: tuple[int, ...]
    stages: tuple[str, ...]
    program: object = field(compare=False, repr=False)


def admit(recipe, mlir, plan, manifest):
    """Cross-check every field before the decoded cuts can drive selection."""
    import pyreloc

    try:
        _validate_base(manifest, (12, 5))
        program = pyreloc.load_d2h_plan(plan)
        decoded = D2HByteRecipe(tuple(program.shape), program.scale, program.original_cut)
        cuts, stages = program.cuts, program.stages
        expected = dict(schema_version=12, wire_version=5, compiler=manifest['compiler'], status='ok',
                        plan_count=1, shape=program.shape, stages=stages, cuts=cuts,
                        scale=decoded.scale, original_cut=decoded.original_cut,
                        input_sha256=hashlib.sha256(mlir).hexdigest(),
                        plan_sha256=hashlib.sha256(plan).hexdigest())
        if recipe != decoded or json.dumps(expected, sort_keys=True) != json.dumps(manifest, sort_keys=True):
            raise ValueError('D2H manifest or recipe mismatch')
    except (pyreloc.DecodeError, RuntimeError, KeyError, AttributeError, TypeError, ValueError) as error:
        raise UnsupportedRecipe('invalid_artifact', str(error)) from error
    return D2HArtifact(decoded, plan, manifest, tuple(cuts), tuple(stages), program)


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


def selection_options(policy, triton, pinning, min_pinned_bytes):
    # Python accepts unbounded nonnegative budgets. Larger limits cannot
    # distinguish any footprints representable by the native descriptors.
    return dict(
        triton=triton, allow_triton=policy.allow_triton, force_cut=policy.force_cut,
        max_device_bytes=min(policy.max_device_bytes, _U64_MAX),
        max_pinned_bytes=min(policy.max_pinned_bytes, _U64_MAX),
        pinning=pinning, min_pinned_bytes=min(min_pinned_bytes or 0, _U64_MAX))


def choose(artifact, policy, *, triton, pinning='auto', min_pinned_bytes=None):
    """Score in microseconds using nominal bandwidths (bytes/us) and fixed launch costs.

    CPU and GPU pointwise passes reuse the widened allocation in place.
    A pinned byte download needs an additional copy to the pageable result.
    """
    n = artifact.program.elements
    candidates = artifact.program.describe(**selection_options(policy, triton, pinning, min_pinned_bytes))
    rows = []
    # Preserve the original diagnostics, including estimates for excluded
    # rows. Only eligible rows participate in the minimum below.
    for candidate in candidates:
        pinned = candidate['pinned']
        gpu = 4 * candidate['gpu_launches'] + candidate['gpu_bytes_per_element'] * n / 400000
        cpu = 3 * candidate['cpu_passes'] + candidate['cpu_bytes_per_element'] * n / 40000
        transfer = candidate['expected_bytes'] / (24000 if pinned else 14000)
        alloc = 2 * candidate['allocations'] + 5 * pinned
        row = {key: candidate[key] for key in ('cut', 'wire_dtype', 'expected_bytes', 'device_bytes',
                                               'pinned_bytes', 'reason', 'implementation')}
        row.update(kernel_origin='selected', compute_us=gpu + cpu, transfer_us=transfer,
                   allocation_us=alloc, estimated_us=transfer + gpu + cpu + alloc)
        rows.append(row)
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
        guard = entry.d2h_guard
        if guard is not None:
            reason = guard.check(x, entry.runtime)
            if reason:
                return _fallback(entry, x, (), reason)
        # From here on a provider may already have submitted work. Propagate errors.
        row = entry.d2h_selection
        cut = row['cut']
        with torch.cuda.device(x.device):
            if row['implementation'] == 'triton_pack':
                from ._rgb8 import pack
                wire = pack(torch, x, a.recipe.scale)
            else:
                wire = x
                for stage in a.stages[:cut]:
                    wire = _stage(wire, stage, a.recipe.scale)
            if wire.nbytes != row['expected_bytes'] or wire.dtype != getattr(torch, row['wire_dtype']):
                raise RuntimeError('D2H wire descriptor mismatch')
            pinned = bool(row['pinned_bytes'])
            host = torch.empty(x.shape, device='cpu', dtype=wire.dtype, pin_memory=pinned)
            host.copy_(wire, non_blocking=False)
            if pinned and cut == 5:
                host = torch.empty_like(host, pin_memory=False).copy_(host)
            for stage in a.stages[cut:]:
                host = _stage(host, stage, a.recipe.scale)
        entry.diagnostics.record_d2h(row, wire.nbytes, entry.d2h_decision_id)
        return host
