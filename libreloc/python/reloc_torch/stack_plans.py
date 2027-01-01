"""Physical choices for one static two-image FX stack, independent of pricing."""

from dataclasses import dataclass, replace
from math import prod

from .artifact import UnsupportedRecipe
from .recipe import StackRecipe
from .runtime import TransportAdapter, bind_plan


KEEP = "detr.v1/keep_fx"
SEPARATE = "detr.v1/separate_transfers"
COMBINED = "detr.v1/stack_transfer"
COMPACT = "detr.v1/compact_inductor"
FUSED = "detr.v1/compact_triton"
# Keep the existing stack_h2d spellings and the #430 replay IDs stable.
DIRECT_MODES = {
    "direct": dict(padding_only=False, specialize=False),
    "direct_padding": dict(padding_only=True, specialize=False),
    "direct_geometry": dict(padding_only=False, specialize=True),
    "direct_geometry_padding": dict(padding_only=True, specialize=True),
}
DIRECT = {
    "detr.v1/direct_stack": DIRECT_MODES["direct"],
    "detr.v1/direct_padding": DIRECT_MODES["direct_padding"],
    "detr.v1/direct_geometry": DIRECT_MODES["direct_geometry"],
    "detr.v1/direct_geometry_padding": DIRECT_MODES["direct_geometry_padding"],
}
PLAN_IDS = (KEEP, SEPARATE, COMBINED, *DIRECT, COMPACT, FUSED)


@dataclass(frozen=True)
class StackPlan:
    """Byte counts are per operand in stack order, except the device totals.

    Device scratch covers explicit intermediate tensors. Inductor workspace,
    allocator overhead and the fresh output are separate. Each blocking
    upload needs its own minimum staging capacity, including cache rounding.
    Cacheable rings can be reused or evicted between uploads.
    """

    plan_id: str
    sources: tuple[str, str]
    retained_fx: tuple[str, ...]
    wire_layout: str
    wire_bytes: tuple[int, int]
    device_scratch_bytes: int
    output_bytes: int
    completion: str
    stream: str = "current_cuda_stream"
    staging_bytes: tuple[int, int] = (0, 0)
    cacheable_bytes: tuple[int, int] = (0, 0)
    copy_modes: tuple[str, ...] = ()
    fill_modes: tuple[str, ...] = ()
    zero_bytes: int = 0
    rejection: str | None = None


def stack_region(gm, candidates, region_reason):
    """Require one unambiguous, checked region for an explicit experiment."""
    if len(candidates) != 1 or not isinstance(candidates[0].recipe, StackRecipe):
        raise UnsupportedRecipe("stack_region", "expected one isolated H2D stack")
    region = candidates[0]
    recipe = region.recipe
    if (len(region.stack_parts) != 2 or len(recipe.destination.shape) != 4 or
            recipe.destination.dtype != "float32" or
            tuple(part.source for part in region.stack_parts) != (region.source, *region.parameters) or
            tuple(part.recipe for part in region.stack_parts) != recipe.slots):
        raise UnsupportedRecipe("stack_region", "expected two static FP32 CHW images")
    nodes = {n.name: n for n in gm.graph.nodes}
    for candidate in (region, *region.stack_parts):
        reason = region_reason(nodes, candidate)
        if reason:
            raise UnsupportedRecipe(reason, candidate.tail)
    if any(nodes[part.source].op != "placeholder" for part in region.stack_parts):
        raise UnsupportedRecipe("stack_region", "expected two image inputs")
    return region


def choices(region):
    """Enumerate boundaries on the original graph before any compilation."""
    sources = tuple(part.source for part in region.stack_parts)
    compact = tuple(4 * prod(d.value for d in slot.source.shape) for slot in region.recipe.slots)
    output = 4 * prod(d.value for d in region.recipe.destination.shape)
    padded = (output // 2, output // 2)
    yield StackPlan(KEEP, sources, region.members, "compact", compact, sum(compact), output,
                    "inductor")
    yield StackPlan(SEPARATE, sources, (region.tail,), "padded", padded, output, output,
                    "blocking_h2d_then_inductor")
    yield StackPlan(COMBINED, sources, (), "padded", padded, 0, output, "blocking")
    for plan_id in DIRECT:
        yield StackPlan(plan_id, sources, (), "compact", compact, 0, output, "blocking")
    # Each checked part starts with a blocking upload and may end in a pad.
    uploads = {part.members[0] for part in region.stack_parts}
    retained = tuple(name for name in region.members if name not in uploads)
    upload = StackPlan(COMPACT, sources, retained, "compact", compact, sum(compact), output,
                       "blocking_h2d_then_inductor", copy_modes=("contiguous", "contiguous"))
    yield upload
    yield replace(upload, plan_id=FUSED, retained_fx=(), completion="blocking_h2d_then_triton")


def _staging(plan, layouts, runtime):
    import pyreloc

    config, _, cached = runtime.placement_configuration()
    options, limits = config["options"], config["resource_limits"]
    rings = tuple(pyreloc.h2d_staging_bytes(layout, n_buffers=options.get("n_buffers", 4),
                                            cached=cached) for layout in layouts)
    if not cached:
        return replace(plan, staging_bytes=rings)
    live = limits["max_live_staging_bytes"]
    retained = tuple(size if size <= limits["max_retained_bytes"] else 0 for size in rings)
    threads = options.get("gather_threads", 1)
    # The pool is borrowed. Only explicitly configured, owned workers are
    # known here. With gather_threads=0 the runtime resolves the CPU count.
    workers = 0 if "gather_pool_threads" in options else max(0, threads - 1)
    # A non-cacheable ring can still execute. Both requests must fit the
    # hard live limit before the first launch.
    exceeds = (not limits["max_contexts"] or not limits["max_contexts_per_device"]
               or workers > limits["max_background_workers"] or (live is not None and max(rings) > live))
    rejection = "resource_limit" if exceeds else None
    return replace(plan, staging_bytes=rings, cacheable_bytes=retained, rejection=rejection)


def prepare(backend, region, plan):
    """Bind only the requested alternative. Never register or execute it here."""
    if plan.plan_id == KEEP:
        return plan, (), {}
    if plan.plan_id in (COMPACT, FUSED) and plan.device_scratch_bytes > backend._stack_scratch_bytes:
        return replace(plan, rejection="stack_scratch_limit"), (), {}
    runtime = backend.runtime
    if type(runtime) is not TransportAdapter or not runtime.available:
        raise UnsupportedRecipe("stack_runtime", "requires the native transport adapter")
    if plan.plan_id == SEPARATE:
        if runtime.placement is not None or runtime._prepared is not None:
            raise UnsupportedRecipe("stack_placement", "a placement policy could reroute individual uploads")
        parts = region.stack_parts
        artifacts = {part.tail: backend.compile_recipe(part.recipe) for part in parts}
        layouts = tuple(bind_plan(artifacts[part.tail], {}) for part in parts)
        return _staging(plan, layouts, runtime), parts, artifacts

    artifact = backend.compile_recipe(region.recipe)
    if plan.plan_id == COMBINED:
        plan = _staging(plan, artifact.layouts, runtime)
    elif plan.plan_id in (COMPACT, FUSED):
        if plan.plan_id == FUSED:
            # Reuse the native proof of top-left CHW with positive-zero padding.
            artifact.with_direct_stack()
            if region.device.index is None:
                raise UnsupportedRecipe("stack_device", "Triton requires an indexed CUDA device")
            if plan.output_bytes // 4 >= 2**31 or region.recipe.destination.shape[1].value * 2 > 65535:
                raise UnsupportedRecipe("stack_grid", "Triton index or grid limit exceeded")
        artifact = artifact.with_compact_stack()
        if (artifact.compact_stack.pitch != plan.device_scratch_bytes or
                artifact.compact_stack.offsets != [0, plan.wire_bytes[0]]):
            raise UnsupportedRecipe("compact_stack_layout", "compact image spans disagree")
    else:
        artifact = artifact.with_direct_stack(**DIRECT[plan.plan_id])
        native = artifact.direct_stack.stack_plan
        plan = replace(plan, copy_modes=tuple(native["copy_modes"]), fill_modes=tuple(native["fill_modes"]),
                       zero_bytes=native["zero_bytes"])
    return plan, (region,), {region.tail: artifact}
