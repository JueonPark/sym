"""Callable ``torch.compile`` backend: guarded replacement of accepted FX regions.

The backend never modifies the captured ``GraphModule``. For each T2 candidate
it compiles (or reuses) an artifact, registers an execution entry, inserts the
functional custom op with explicit symbolic output metadata, redirects the
region's tail uses, and erases only the verified member nodes. Rejected regions
keep their original nodes. The returned callable owns the rewritten graph and
its handle registrations; a backend ``close()`` releases them explicitly.
"""

from __future__ import annotations

import copy
import operator
import os
import threading
import weakref

from . import compat, stack_plans
from .artifact import CompiledRecipe, UnsupportedRecipe
from .cache import DEFAULT_CAPACITY, REGISTRY, ArtifactCache, artifact_key
from .diagnostics import Diagnostics
from .recipe import (AsyncH2DRecipe, D2HByteRecipe, MaskedFillRecipe, RepeatedReadRecipe,
                     ConcatRecipe, CopyRecipe, PlacementRecipe, Recipe, SplitRecipe,
                     StackRecipe, TensorSpec, UnbindRecipe)
from .resources import AUTO, _transfer_configuration
from .runtime import ExecutionEntry, TransportAdapter
from .symbolic import Add, Const, FloorDiv, Mod, Mul, Symbol, dense_strides, expression


# Omission selects AUTO only for our own adapter. An injected runtime keeps its
# policy, while explicitly configuring AUTO alongside it remains ambiguous.
_UNSPECIFIED_RESOURCES = object()

# The two direct optimizations are independent. Keep the original direct
# path available for comparisons and preserve staged placement by default.
_STACK_H2D = stack_plans.DIRECT_MODES


def _tensor_arguments(values):
    import torch
    from torch.utils._pytree import tree_flatten

    return [value for value in tree_flatten(values)[0] if isinstance(value, torch.Tensor)]


def _needs_autograd(values):
    import torch

    return torch.is_grad_enabled() and any(t.requires_grad for t in _tensor_arguments(values))


def identity_recipe(rank, dtype, direction):
    """Symbolic identity recipe shared by all eager transfers of one rank/dtype/direction."""
    if rank < 1:
        raise UnsupportedRecipe("unsupported_rank", "identity recipe requires rank >= 1")
    shape = tuple(Symbol(f"s{axis}") for axis in range(rank))
    descriptor = TensorSpec(shape, dense_strides(shape), Const(0), dtype)
    return Recipe(descriptor, (), descriptor, direction)


class GraphCallable:
    """Owns graph handles and an optional inference-only Inductor executor."""

    def __init__(self, original, rewritten, registrations, *, executor=None, backend=None, guards=()):
        self.original = original
        self.rewritten = rewritten
        self._registrations = list(registrations)
        self._guards = guards
        self._executor = executor
        self._backend = backend

    @property
    def handles(self):
        return tuple(registration.handle for registration in self._registrations)

    def __call__(self, *args, **kwargs):
        if self._backend is not None:
            self._backend._require_open()
        if self._executor is not None:
            _require_inference()
        # Direct FX callers may change the backing layout or expand_as
        # shape. Replay the whole graph before submitting any transfers.
        for position, name, spec, reason in self._guards:
            source = args[position] if position < len(args) else kwargs.get(name)
            if reason == "broadcast_witness":
                if (compat.is_plain_tensor_or_parameter(source) and not source.is_nested
                        and tuple(source.shape) == spec):
                    continue
                self._backend.diagnostics.record_fallback(reason)
                return self.original(*args, **kwargs)
            if (not compat.is_plain_tensor_or_parameter(source) or source.device.type != "cpu"
                    or source.is_nested or not source.is_contiguous()
                    or compat.dtype_name(source.dtype) != spec.dtype
                    or tuple(source.shape) != tuple(d.value for d in spec.shape)
                    or tuple(source.stride()) != tuple(s.value for s in spec.strides)
                    or source.storage_offset() != 0
                    or (reason == "stack_source" and (
                        source.is_neg() or source.is_conj()
                        or source.untyped_storage().nbytes() < source.nbytes))):
                if reason == "stack_source":
                    raise UnsupportedRecipe(reason, name)
                self._backend.diagnostics.record_fallback(reason)
                return self.original(*args, **kwargs)
        if self._executor is not None:
            self._backend.diagnostics.increment("inductor_executions")
            return self._executor(*args, **kwargs)
        if (
            self.rewritten is None
            or self.rewritten is self.original
            or _needs_autograd((args, kwargs))
        ):
            return self.original(*args, **kwargs)
        return self.rewritten(*args, **kwargs)

    def release(self):
        registrations, self._registrations = self._registrations, []
        for registration in registrations:
            registration.release()


class RelocBackend:
    """``RelocBackend(compiler=..., runtime=...)`` is a Dynamo backend callable.

    Default construction resolves the bundled R1 exporter (or explicit
    ``SYM_RELOC_EXPORT`` / ``SYM_OPT`` override) and R2 transport lazily. ``stats()`` returns a plain
    snapshot; ``close()`` invalidates every live handle and later use.
    Omitted ``transfer_resources`` selects ``AUTO`` for the owned adapter,
    sharing a lazy cache across compiled/eager layout calls. Explicit ``None``
    uses per-call resources. Resource owners and injected runtimes are borrowed;
    ``transfer_options`` copies the buffer/stream/gather execution settings.
    ``indexed_h2d`` optionally overrides blocking indexed uploads only.
    ``stack_h2d="direct"`` selects blocking pitched copies into a zeroed
    CUDA batch for two FP32 CHW images with right/bottom zero padding.
    ``direct_padding`` zeroes only padding, ``direct_geometry`` coalesces
    channel copies and ``direct_geometry_padding`` combines both.
    Other stack layouts keep the original FX graph in this mode.
    With Inductor, ``stack_plan`` forces one plan ID from ``stack_plans``
    for a single two-image region. An unavailable choice raises before
    rewriting the graph. Omit this option to keep normal backend behavior.
    ``stack_scratch_bytes`` bounds the compact CUDA backing for the
    Inductor and Triton layout plans separately from the final output.
    ``compute_backend="inductor"`` passes the rewritten graph through Inductor
    and requires no_grad/inference_mode at capture and execution. Compilation
    errors propagate; CUDA graph capture and training are not supported in this
    mode. ``inductor_options`` configures the qualified Inductor compiler.
    """

    def __init__(
        self,
        *,
        compiler=None,
        runtime=None,
        transfer_resources=_UNSPECIFIED_RESOURCES,
        transfer_options=None,
        indexed_h2d=None,
        stack_h2d="staged",
        stack_plan=None,
        stack_scratch_bytes=32 << 20,
        cache_capacity=DEFAULT_CAPACITY,
        importer=None,
        registry=REGISTRY,
        compute_backend="eager",
        inductor_options=None,
        placement=None,
        d2h_policy=None,
        d2h_shadow=None,
        d2h_admission=None,
        prepared_execution=False,
        consumer_layout=False,
    ):
        if stack_h2d not in ("staged", *_STACK_H2D):
            raise ValueError(f"stack_h2d must be one of {('staged', *_STACK_H2D)}")
        self._stack_h2d = stack_h2d
        if stack_plan is not None:
            if stack_plan not in stack_plans.PLAN_IDS:
                raise ValueError(f"stack_plan must be one of {stack_plans.PLAN_IDS}")
            if compute_backend != "inductor" or stack_h2d != "staged" or consumer_layout:
                raise ValueError("stack_plan requires compute_backend='inductor', "
                                 "stack_h2d='staged' and no consumer_layout")
        self._stack_plan = stack_plan
        if type(stack_scratch_bytes) is not int or stack_scratch_bytes < 0:
            raise ValueError("stack_scratch_bytes must be a nonnegative integer")
        self._stack_scratch_bytes = stack_scratch_bytes
        if compute_backend not in ("eager", "inductor"):
            raise ValueError("compute_backend must be 'eager' or 'inductor'")
        if inductor_options is not None and compute_backend != "inductor":
            raise ValueError("inductor_options requires compute_backend='inductor'")
        from .consumer_layout import normalize_policy as normalize_consumer_policy
        self._consumer_layout = normalize_consumer_policy(consumer_layout)
        self._consumer_decisions = []
        self._compute_backend = compute_backend
        self._inductor_options = dict(inductor_options or {})
        if self._inductor_options.get("triton.cudagraphs"):
            raise ValueError("Sym transfer ops do not support CUDA graph capture")
        self._inductor_options["triton.cudagraphs"] = False
        if placement is not None:
            from .placement import PlacementPolicy
            if not isinstance(placement, PlacementPolicy):
                raise TypeError("placement must be PlacementPolicy or None")
            if runtime is not None:
                raise ValueError("custom runtime owns its placement policy")
        from .d2h import D2HPolicy
        if d2h_policy is not None and not isinstance(d2h_policy, D2HPolicy):
            raise TypeError("d2h_policy must be D2HPolicy or None")
        if d2h_shadow is not None:
            from .d2h_shadow import D2HShadow
            if not isinstance(d2h_shadow, D2HShadow):
                raise TypeError("d2h_shadow must be a D2HShadow or None")
        self._d2h_cache = None
        if d2h_admission is not None:
            from .d2h_admission import D2HAdmission, DecisionCache
            if not isinstance(d2h_admission, D2HAdmission):
                raise TypeError("d2h_admission must be D2HAdmission or None")
            if d2h_shadow is not None:
                raise ValueError("D2H admission and shadow are mutually exclusive")
            self._d2h_cache = DecisionCache(cache_capacity)
        self._d2h_admission = d2h_admission
        self._d2h_shadow = d2h_shadow
        self._placement = placement
        from .automatic import normalize_policy
        self._prepared_execution = normalize_policy(prepared_execution)
        if runtime is not None and self._prepared_execution is not None:
            raise ValueError("custom runtime owns its prepared execution policy")
        if isinstance(runtime, TransportAdapter) and runtime._prepared is not None:
            raise ValueError(
                "prepared execution requires a backend-owned adapter; "
                "share TransferResources across backends instead"
            )
        if transfer_resources is _UNSPECIFIED_RESOURCES:
            transfer_resources = AUTO if runtime is None else None
        if runtime is not None and (transfer_resources is not None or transfer_options is not None
                                    or indexed_h2d is not None):
            raise ValueError("custom runtime owns its policy; configure transfer resources/options on it")
        self._transfer_options = _transfer_configuration(transfer_resources, transfer_options, indexed_h2d=indexed_h2d)
        self._indexed_h2d = indexed_h2d
        self._d2h_policy = d2h_policy or D2HPolicy(
            max_pinned_bytes=(256 << 20) if self._transfer_options.get('pinning') == 'pinned' else 0)
        self._transfer_resources = transfer_resources
        self._owns_runtime = runtime is None
        self._pid = os.getpid()
        self._execution_closed = threading.Event()
        self._compiler = compiler
        self._runtime = runtime
        self._importer = importer
        self._registry = registry
        from .async_h2d import PendingUploads
        self._uploads = PendingUploads()
        self._row_uploads = None
        self.diagnostics = Diagnostics()
        self._cache = ArtifactCache(cache_capacity)
        self._live = weakref.WeakKeyDictionary()
        self._gpu_regions = []
        self._lock = threading.RLock()
        self._replaced = 0
        self._closed = False

    @property
    def compiler(self):
        if self._compiler is None:
            from .compiler import CompilerClient

            self._compiler = CompilerClient.from_environment()
        return self._compiler

    @property
    def runtime(self):
        self._check_process()
        with self._lock:
            self._require_open()
            if self._runtime is None:
                self._runtime = TransportAdapter(
                    transfer_resources=self._transfer_resources,
                    transfer_options=self._transfer_options,
                    indexed_h2d=self._indexed_h2d,
                    placement=self._placement,
                    prepared_execution=self._prepared_execution or False,
                )
            return self._runtime

    @property
    def importer(self):
        if self._importer is None:
            from .fx_import import import_graph

            self._importer = import_graph
        return self._importer

    @property
    def closed(self):
        return self._closed

    def _require_open(self):
        self._check_process()
        if self._closed:
            raise RuntimeError("RelocBackend is closed")

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError("process_mismatch: RelocBackend belongs to another process")

    def stats(self):
        self._check_process()
        if self._row_uploads is not None:
            self._row_uploads.poll()
        result = self.diagnostics.snapshot()
        with self._lock:
            result["replaced_regions"] = self._replaced
            result["live_handles"] = len(self._live)
            runtime = self._runtime
            regions = tuple(self._gpu_regions)
            result["closed"] = self._closed
            result["compute_backend"] = self._compute_backend
        result["gpu_replay"] = [region.stats() for region in regions]
        from dataclasses import asdict
        with self._lock:
            decisions = tuple(self._consumer_decisions)
        result["consumer_layout"] = dict(selected=sum(d.selected for d in decisions),
            decisions=[asdict(d) for d in decisions])
        if self._d2h_cache is not None:
            result.setdefault("d2h_admission", {})["cache"] = self._d2h_cache.stats()
        result["cache_entries"] = len(self._cache)
        result["cache_rejections"] = self._cache.rejections
        if self._placement is not None:
            result["placement"] = self._placement.stats()
        # Custom adapters need not expose resource counters. Do not construct
        # the lazy adapter/cache merely to observe it, or hold backend locks
        # across an injected adapter's code.
        result["transfer_resources"] = (
            runtime.resource_stats() if isinstance(runtime, TransportAdapter) else None
        )
        prepared = runtime.prepared_stats() if isinstance(runtime, TransportAdapter) else None
        result["prepared_execution"] = prepared
        if prepared is not None:
            native = prepared['native']
            result['typed_executions'] += native['typed_executions']
            result['typed_payload_bytes'] += native['typed_payload_bytes']
            for row, count in native['typed_dispatches'].items():
                result['dispatches'][row] = result['dispatches'].get(row, 0) + count
        return result

    def prepare_gpu_region(self, function, *example_args, policy=None, device=None, **example_kwargs):
        """Own an explicit pure GPU region downstream of prepared transfers.

        Mutable weights/state must be arguments. Prepare additional buckets on
        the returned owner, then freeze it before concurrent serving. Whole
        native-transfer graphs remain ineligible for Inductor CUDA capture.
        """
        from .gpu_replay import GPUReplay
        self._require_open()
        with self._lock:
            self._require_open()
            region = GPUReplay(function, policy=policy, device=device)
            try:
                region.prepare(*example_args, **example_kwargs)
            except BaseException:
                region.close()
                raise
            self._gpu_regions.append(region)
            return region

    def close(self):
        self._check_process()
        with self._lock:
            self._closed = True
            self._execution_closed.set()
            live = list(self._live.items())
            self._live.clear()
            runtime = self._runtime if self._owns_runtime else None
            regions = tuple(self._gpu_regions)
        for region in regions:
            region.close()
        for registration, entry in live:
            entry.close()
            registration.release()
        if runtime is not None:
            runtime.close()
        self._uploads.close()
        if self._row_uploads is not None:
            self._row_uploads.close()

    def compile_recipe(self, recipe, *, _with_status=False):
        """Compile through the bounded cache; rejections raise ``UnsupportedRecipe``."""
        self._require_open()
        if isinstance(recipe, (AsyncH2DRecipe, D2HByteRecipe)):
            if isinstance(recipe, AsyncH2DRecipe):
                from .async_h2d import AsyncH2DArtifact as ExpectedArtifact, admit
            else:
                from .d2h import D2HArtifact as ExpectedArtifact, admit
            from .mlir_emit import emit_mlir

            def compile_transfer():
                result = self.compiler.compile(recipe)
                if not isinstance(result, ExpectedArtifact) or result.recipe != recipe:
                    raise UnsupportedRecipe("invalid_artifact", "expected a matching transfer plan")
                return admit(recipe, emit_mlir(recipe).encode(), result.plan, result.manifest)

            key = (recipe, self.compiler.identity, self.runtime.capability_identity)
            return self._cache.get_or_compile(key, compile_transfer, self.diagnostics, with_status=_with_status)

        if isinstance(recipe, (MaskedFillRecipe, RepeatedReadRecipe, PlacementRecipe, SplitRecipe, UnbindRecipe)):
            from .compiler import CompilerClient
            from .mlir_emit import emit_mlir
            from .masked_fill import MaskedFillArtifact, admit_masked_fill
            from .window_artifact import (BroadcastArtifact, PlacementArtifact, SplitArtifact,
                                          UnbindArtifact, admit_placement)

            def compile_placement():
                compiled = self.compiler.compile(recipe)
                expected = (MaskedFillArtifact if isinstance(recipe, MaskedFillRecipe) else
                            BroadcastArtifact if isinstance(recipe, RepeatedReadRecipe) else
                            UnbindArtifact if isinstance(recipe, UnbindRecipe) else
                            SplitArtifact if isinstance(recipe, SplitRecipe) else PlacementArtifact)
                if not isinstance(compiled, expected):
                    raise UnsupportedRecipe("missing_artifact", "expected a compiled placement")
                artifact = compiled if isinstance(compiled, (MaskedFillArtifact, BroadcastArtifact, UnbindArtifact)) else compiled.window
                if not artifact.plan:
                    raise UnsupportedRecipe("missing_artifact", "empty placement plan")
                if compiled.recipe != recipe:
                    raise UnsupportedRecipe("invalid_artifact", "input or placement mismatch")
                if type(self.compiler) is not CompilerClient:
                    admit = admit_masked_fill if isinstance(recipe, MaskedFillRecipe) else admit_placement
                    compiled = admit(recipe, emit_mlir(recipe).encode(), artifact.plan, artifact.manifest)
                if isinstance(recipe, StackRecipe) and self._stack_h2d != "staged":
                    return compiled.with_direct_stack(**_STACK_H2D[self._stack_h2d])
                return compiled

            key = (recipe, self.compiler.identity, self.runtime.capability_identity)
            return self._cache.get_or_compile(key, compile_placement, self.diagnostics)

        key = artifact_key(
            recipe,
            compiler_identity=self.compiler.identity,
            runtime_capability=self.runtime.capability_identity,
        )

        def compile_checked():
            from .compiler import CompilerClient

            compiled = self.compiler.compile(recipe)
            if not isinstance(compiled, CompiledRecipe) or not compiled.plan_bytes:
                raise UnsupportedRecipe("missing_artifact", "no compiled plan for this recipe")
            if compiled.recipe != recipe or compiled.wire_version != key.wire_version:
                raise UnsupportedRecipe("invalid_artifact", "compiled recipe or wire version mismatch")
            # CompilerClient admits both fresh and disk-backed artifacts. Apply
            # the same decoder and manifest checks to injected compiler results
            # before caching them or registering a handle.
            if type(self.compiler) is not CompilerClient:
                try:
                    checked = CompiledRecipe.from_bytes(compiled.to_bytes())
                except (RuntimeError, ValueError, TypeError, KeyError) as error:
                    raise UnsupportedRecipe("invalid_artifact", str(error)) from error
                if checked != compiled:
                    raise UnsupportedRecipe("invalid_artifact", "compiled metadata mismatch")
            return compiled

        return self._cache.get_or_compile(key, compile_checked, self.diagnostics)

    def eager_entry(self, src, device, original, direction=None):
        """Identity entry for an eligible eager transfer of the current source descriptor."""
        self._require_open()
        if direction is None:
            direction = "h2d" if src.device.type == "cpu" else "d2h"
        dtype = compat.dtype_name(src.dtype)
        compiled = self.compile_recipe(identity_recipe(src.dim(), dtype, direction))
        entry = ExecutionEntry(
            compiled=compiled,
            original=original,
            runtime=self.runtime,
            diagnostics=self.diagnostics,
            closed_event=self._execution_closed,
        )
        # Eager entries are never registered; give diagnostics a stable label.
        entry.handle = f"eager/{direction}/{dtype}/rank{src.dim()}"
        return entry

    def consumer_partitions(self, gm, example_inputs=None):
        """Inspect guarded single-upload partitions. No binding or dispatch."""
        from .consumer_partitions import lower

        self._require_schedule_query()
        return lower(gm, example_inputs)

    def prefetch_schedules(self, gm, example_inputs=None):
        """Inspect conditional upload schedules before FX rewrite. No dispatch."""
        from .prefetch import lower

        self._require_schedule_query()
        return lower(gm, example_inputs, self.importer)

    def _require_schedule_query(self):
        self._require_open()
        _require_inference()
        if (self._compute_backend != "inductor" or self._stack_plan is not None
                or self._stack_h2d != "staged" or self._consumer_layout):
            raise ValueError("schedule inspection requires Inductor without layout or stack overrides")

    def stack_plans(self, gm, example_inputs):
        """Inspect static feasibility without FX edits, handles or CUDA work.

        This may populate the artifact cache. Device availability, concurrent
        leases and actual allocations are checked at execution.
        """
        from dataclasses import replace

        self._require_open()
        if self._compute_backend != "inductor" or self._stack_h2d != "staged" or self._consumer_layout:
            raise ValueError("stack_plans requires Inductor without stack_h2d or consumer_layout overrides")
        report = self.importer(gm, example_inputs)
        region = stack_plans.stack_region(gm, report.candidates, _region_reason)
        plans = []
        for plan in stack_plans.choices(region):
            try:
                plan, _, _ = stack_plans.prepare(self, region, plan)
            except UnsupportedRecipe as error:
                plan = replace(plan, rejection=error.reason)
            plans.append(plan)
        return tuple(plans)

    def _force_stack(self, gm, candidates, example_inputs):
        region = stack_plans.stack_region(gm, candidates, _region_reason)
        choices = {p.plan_id: p for p in stack_plans.choices(region)}
        plan, selected, artifacts = stack_plans.prepare(self, region, choices[self._stack_plan])
        if plan.rejection:
            raise UnsupportedRecipe(plan.rejection, plan.plan_id)
        if selected:
            import pyreloc

            if not pyreloc.cuda_enabled:
                raise UnsupportedRecipe("cuda_unavailable", plan.plan_id)
        # Guard both inputs before entering Inductor. In particular, a bad
        # second input must never be discovered after the first H2D.
        inputs = (n for n in gm.graph.nodes if n.op == "placeholder")
        positions = {n.name: (i, n.target) for i, n in enumerate(inputs)}
        guards = [(*positions[name], slot.source, "stack_source")
                  for name, slot in zip(plan.sources, region.recipe.slots, strict=True)]
        rewritten, registrations, _ = self._rewrite(gm, selected, example_inputs, prepared=artifacts)
        return rewritten, registrations, guards

    def __call__(self, gm, example_inputs):
        self._require_open()
        compat.check_version()
        self.diagnostics.increment("dynamo_compiles")
        if self._compute_backend == "inductor":
            _require_inference()
        if _needs_autograd(tuple(example_inputs or ())):
            self.diagnostics.record_exclusion("requires_grad")
            return GraphCallable(gm, None, ())
        layout_graph = gm
        if self._consumer_layout is not None:
            from .consumer_layout import lower_consumer_layout
            layout_graph, decisions = lower_consumer_layout(gm, example_inputs, policy=self._consumer_layout)
            with self._lock:
                self._consumer_decisions.extend(decisions)
        report = self.importer(layout_graph, example_inputs)
        for exclusion in report.exclusions:
            self.diagnostics.record_exclusion(exclusion.reason)
        if self._stack_plan is None:
            rewritten, registrations, guards = self._rewrite(layout_graph, report.candidates, example_inputs)
        else:
            rewritten, registrations, guards = self._force_stack(layout_graph, report.candidates, example_inputs)
        if self._compute_backend == "inductor":
            try:
                # Inductor/AOT may mutate their input graph. Keep both our
                # original fallback and inspectable rewritten graph intact.
                from torch.fx import GraphModule

                graph = GraphModule(rewritten, copy.deepcopy(rewritten.graph))
                executor = compat.compile_inductor(graph, example_inputs, self._inductor_options)
            except Exception:
                self.diagnostics.increment("inductor_compile_failures")
                for registration in registrations:
                    with self._lock:
                        entry = self._live.pop(registration, None)
                    if entry is not None:
                        entry.close()
                    registration.release()
                raise
            self.diagnostics.increment("inductor_compiles")
            return GraphCallable(gm, rewritten, registrations, executor=executor, backend=self, guards=guards)
        return GraphCallable(gm, rewritten, registrations,
                             backend=self if guards or layout_graph is not gm else None, guards=guards)

    def _rewrite(self, gm, candidates, example_inputs=None, *, prepared=None):
        from torch.fx import GraphModule

        if not candidates:
            return gm, (), ()
        originals = {node.name: node for node in gm.graph.nodes}
        graph = None
        nodes = None
        registrations = []
        guards = []
        replaced = 0
        for candidate in candidates:
            self.diagnostics.increment("fx_matches")
            if not isinstance(getattr(candidate, "recipe", None), (Recipe, AsyncH2DRecipe, D2HByteRecipe, MaskedFillRecipe, RepeatedReadRecipe, PlacementRecipe, SplitRecipe, UnbindRecipe)):
                self.diagnostics.record_fold_failure("missing_recipe")
                continue
            if isinstance(candidate.recipe, (AsyncH2DRecipe, D2HByteRecipe, MaskedFillRecipe, RepeatedReadRecipe, PlacementRecipe, SplitRecipe, UnbindRecipe)) and (
                    type(self.runtime) is not TransportAdapter or not self.runtime.available):
                kind = (candidate.recipe.kind if isinstance(candidate.recipe, (AsyncH2DRecipe, D2HByteRecipe, MaskedFillRecipe, RepeatedReadRecipe)) else
                        "unbind" if isinstance(candidate.recipe, UnbindRecipe) else
                        "split" if isinstance(candidate.recipe, SplitRecipe) else
                        "copy" if isinstance(candidate.recipe, CopyRecipe) else
                        "concat" if isinstance(candidate.recipe, ConcatRecipe) else "stack")
                self.diagnostics.record_exclusion(kind + "_runtime")
                continue
            if getattr(candidate, "row_upload", None) == "nonblocking" and (
                    type(self.runtime) is not TransportAdapter or not self.runtime.available
                    or self._transfer_options.get("pinning") == "pageable"):
                self.diagnostics.record_exclusion("row_scale_runtime")
                continue
            # Cheap structural checks first, on the untouched graph; compile
            # and copy only for a region that can actually be replaced.
            reason = _region_reason(originals, candidate)
            if reason is not None:
                self.diagnostics.record_exclusion(reason)
                continue
            try:
                if prepared is not None:
                    compiled = prepared[candidate.tail]
                elif (self._d2h_shadow or self._d2h_admission) and isinstance(candidate.recipe, D2HByteRecipe):
                    compiled, cache = self.compile_recipe(candidate.recipe, _with_status=True)
                else:
                    compiled = self.compile_recipe(candidate.recipe)
            except UnsupportedRecipe as error:
                self.diagnostics.record_fold_failure(error.reason)
                continue
            if isinstance(candidate.recipe, AsyncH2DRecipe) and not hasattr(compiled.program, 'submit'):
                self.diagnostics.record_exclusion('async_h2d_runtime')
                continue
            if isinstance(candidate.recipe, D2HByteRecipe):
                from .d2h import choose, triton_available
                triton = triton_available()
                decision_id = guard = None
                config = self._d2h_admission or self._d2h_shadow
                if config is not None:
                    from .d2h_shadow import execution_context, isolated_graph
                    graph_id = isolated_graph(gm, candidate)
                    source = compat.graph_value(originals[candidate.source])
                    if source is None and example_inputs:
                        names = (node.name for node in gm.graph.nodes if node.op == "placeholder")
                        source = dict(zip(names, example_inputs)).get(candidate.source)
                    source_device = getattr(source, "device", None)
                    execution = execution_context(source_device, self._compute_backend,
                                                  self._inductor_options, config.context)
                if self._d2h_admission is not None:
                    if graph_id == "unknown":
                        from .d2h_profile import digest
                        execution["surrounding_graph"] = digest(gm.code)
                    record, selection, rows, guard = self._d2h_cache.decide(
                        config, compiled, self._d2h_policy, self._transfer_options, triton,
                        graph=graph_id, execution=execution, source=source,
                        compiler=self.compiler, runtime=self.runtime)
                    decision_id = self.diagnostics.record_decision(record, cache, admission=True)
                else:
                    selection, rows = choose(
                        compiled, self._d2h_policy, triton=triton,
                        pinning=self._transfer_options.get('pinning', 'auto'),
                        min_pinned_bytes=self._transfer_options.get('min_pinned_bytes'))
                    if self._d2h_shadow is not None:
                        record = config.evaluate(compiled, self._d2h_policy, self._transfer_options,
                                                 triton, selection, rows, graph=graph_id,
                                                 execution=execution, device=source_device, compiler=self.compiler)
                        decision_id = self.diagnostics.record_shadow(record, cache)
                self.diagnostics.record_d2h_plan(compiled, selection, rows)
                if selection is None:
                    if self._d2h_admission is None:
                        self.diagnostics.record_exclusion('d2h_budget')
                    continue
            if graph is None:
                graph = copy.deepcopy(gm.graph)
                nodes = {node.name: node for node in graph.nodes}
            reason = _region_reason(nodes, candidate)
            if reason is not None:
                self.diagnostics.record_exclusion(reason)
                continue
            root = nodes[candidate.source]
            members = [nodes[name] for name in candidate.members]
            tail = members[-1]
            device = candidate.device
            if device is None:
                value = compat.graph_value(tail)
                if not compat.is_tensor(value):
                    self.diagnostics.record_exclusion("metadata_unavailable")
                    continue
                device = value.device
            entry = ExecutionEntry(
                compiled=compiled,
                original=candidate.original,
                runtime=self.runtime,
                diagnostics=self.diagnostics,
                symbolic_bindings=candidate.symbolic_bindings,
                extent_guards=candidate.extent_guards,
                closed_event=self._execution_closed,
                indexed=candidate.index is not None,
            )
            entry.fx_region = True
            entry.forced_plan = self._stack_plan
            if isinstance(candidate.recipe, StackRecipe) and compiled.compact_stack is not None:
                from .transport import prepare_compact
                entry.compact_placement = prepare_compact(compiled, device, self._stack_scratch_bytes)
                if self._stack_plan == stack_plans.FUSED:
                    try:
                        from ._stack_triton import prepare
                    except ImportError as error:
                        raise UnsupportedRecipe("triton_unavailable", str(error)) from error
                    entry.compact_layout = prepare(compiled.recipe, device)
            entry.row_upload = getattr(candidate, "row_upload", None)
            with self._lock:
                self._require_open()
                if entry.row_upload == "nonblocking":
                    from .row_scale import RowUploads
                    if self._row_uploads is None:
                        self._row_uploads = RowUploads(self.diagnostics)
                    entry.row_uploads = self._row_uploads
                registration = self._registry.register(entry)
                self._live[registration] = entry
            if self._stack_plan == stack_plans.COMPACT:
                _insert_compact_stack(graph, nodes, candidate, compiled, registration.handle)
                registrations.append(registration)
                replaced += 1
                continue
            if isinstance(candidate.recipe, SplitRecipe):
                _insert_split(graph, root, members, compiled.recipe, registration.handle, device)
                registrations.append(registration)
                replaced += 1
                continue
            if isinstance(candidate.recipe, (RepeatedReadRecipe, UnbindRecipe)):
                inputs = [n for n in graph.nodes if n.op == "placeholder"]
                spec = compiled.recipe.source
                if isinstance(candidate.recipe, RepeatedReadRecipe):
                    if candidate.recipe.scalar:
                        spec = TensorSpec((), (), Const(0), spec.dtype)
                    guards.append((inputs.index(root), root.target, spec, candidate.recipe.kind + "_source"))
                    for name in candidate.parameters:
                        witness = nodes[name]
                        guards.append((inputs.index(witness), witness.target,
                                       candidate.recipe.shape, "broadcast_witness"))
                    _insert_broadcast(graph, root, members, compiled, registration.handle, device)
                else:
                    guards.append((inputs.index(root), root.target, spec, "unbind_source"))
                    _insert_unbind(graph, root, members, compiled, registration.handle, device)
                registrations.append(registration)
                replaced += 1
                continue
            if isinstance(candidate.recipe, AsyncH2DRecipe):
                from .ops import ASYNC_H2D_OP
                entry.uploads = self._uploads
                inputs = [n for n in graph.nodes if n.op == "placeholder"]
                shape = tuple(map(Const, compiled.recipe.shape))
                spec = TensorSpec(shape, dense_strides(shape), Const(0), compiled.recipe.dtype)
                guards.append((inputs.index(root), root.target, spec, "async_h2d_source"))
                with graph.inserting_before(tail):
                    op_node = graph.call_function(ASYNC_H2D_OP, (root, registration.handle, device))
            elif isinstance(candidate.recipe, D2HByteRecipe):
                from .ops import D2H_OP
                entry.d2h_selection = (dict(selection, id=record['heuristic']['id'])
                                       if self._d2h_shadow else selection)
                entry.d2h_guard = guard
                entry.d2h_decision_id = decision_id
                with graph.inserting_before(tail):
                    op_node = graph.call_function(D2H_OP, (root, registration.handle))
            elif isinstance(candidate.recipe, MaskedFillRecipe):
                from .ops import MASKED_FILL_OP
                mask = nodes[candidate.parameters[0]]
                with graph.inserting_before(tail):
                    op_node = graph.call_function(MASKED_FILL_OP, (root, mask, registration.handle, device))
            else:
                with graph.inserting_before(tail):
                    op_node = _insert_transfer(
                        graph, root, tail, compiled, registration.handle, device,
                        [nodes[name] for name in candidate.parameters],
                        nodes[candidate.index] if candidate.index is not None else None,
                    )
            tail.replace_all_uses_with(op_node)
            for member in reversed(members):
                if member.users:
                    raise RuntimeError(f"region member {member.name} is still used after redirection")
                graph.erase_node(member)
            registrations.append(registration)
            replaced += 1
        if not replaced:
            return gm, (), ()
        graph.lint()
        rewritten = GraphModule(gm, graph)
        with self._lock:
            self._replaced += replaced
        return rewritten, registrations, guards


def _require_inference():
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("Sym + Inductor requires torch.no_grad() or torch.inference_mode(); "
                           "use Inductor alone for training")


def _region_reason(nodes, candidate):
    """Structural exclusion for a candidate over `nodes`, or None when replaceable."""
    root = nodes.get(candidate.source)
    members = [nodes.get(name) for name in candidate.members]
    if root is None or any(member is None for member in members):
        return "graph_mismatch"
    if isinstance(candidate.recipe, CopyRecipe) and members[-1].users:
        return "escaping_copy"
    if isinstance(candidate.recipe, SplitRecipe):
        return None if len(members) == len(candidate.recipe.pieces) else "graph_mismatch"
    if isinstance(candidate.recipe, RepeatedReadRecipe):
        # Other users retain the original CPU view, including its aliases.
        return None if len(members) == 2 else "graph_mismatch"
    member_set = set(members)
    if any(user not in member_set for member in members[:-1] for user in member.users):
        return "escaping_intermediate"
    return None


def _insert_compact_stack(graph, nodes, candidate, compiled, handle):
    """Replace just the two uploads. Preserve both original pads and the join."""
    import torch
    from .ops import COMPACT_STACK_OP

    parts = candidate.stack_parts
    sources = [nodes[part.source] for part in parts]
    # The first transfer in FX need not be the first operand of the stack.
    with graph.inserting_before(nodes[candidate.members[0]]):
        backing = graph.call_function(COMPACT_STACK_OP,
                                      (sources, handle, list(compiled.compact_shape), candidate.device))
        for part, offset in zip(parts, compiled.compact_stack.offsets, strict=True):
            spec = part.recipe.source
            shape = [d.value for d in spec.shape]
            strides = [s.value for s in spec.strides]
            image = graph.call_function(torch.ops.aten.as_strided.default,
                                        (backing, shape, strides, offset // compiled.layouts[0].element_size))
            nodes[part.members[0]].replace_all_uses_with(image)
    for part in parts:
        graph.erase_node(nodes[part.members[0]])


def _insert_broadcast(graph, root, members, compiled, handle, device):
    import torch
    from .ops import BROADCAST_OP

    view, transfer = members
    recipe = compiled.recipe
    compact = [d.value for d in recipe.source.shape]
    with graph.inserting_before(transfer):
        if recipe.scalar:
            root = graph.call_function(torch.ops.aten.view.default, (root, compact))
        backing = graph.call_function(BROADCAST_OP, ([root], handle, compact, device))
        repeated = graph.call_function(torch.ops.aten.as_strided.default,
                                       (backing, list(compiled.tiles), list(compiled.reads), 0))
        # Admission proves the write map is exactly contiguous. Clone gives
        # the result fresh storage even if no compute consumer is fused.
        dense = graph.call_function(torch.ops.aten.clone.default, (repeated,),
                                    {"memory_format": torch.contiguous_format})
        if compiled.tiles != recipe.shape:
            # The dense temporary has no other users. Collapse tile axes
            # without exposing a view of the backing or allocating again.
            dense = graph.call_function(torch.ops.aten._unsafe_view.default, (dense, list(recipe.shape)))
    transfer.replace_all_uses_with(dense)
    graph.erase_node(transfer)
    if not view.users:
        graph.erase_node(view)


def _insert_unbind(graph, root, members, compiled, handle, device):
    import torch
    from .ops import UNBIND_OP

    tail = members[-1]
    shape = [d.value for d in compiled.recipe.view_shape]
    views = {}
    with graph.inserting_before(members[0]):
        packed_shape = [d.value for d in compiled.recipe.source.shape]
        backing = graph.call_function(UNBIND_OP, ([root], handle, packed_shape, device))
        backing.meta = dict(members[0].meta)

        def view(index):
            index %= len(compiled.offsets)
            if index not in views:
                views[index] = graph.call_function(
                    torch.ops.aten.as_strided.default,
                    (backing, shape, list(compiled.strides), compiled.offsets[index]))
            return views[index]

        for user in list(tail.users):
            if user.op != 'output':
                result = view(user.args[1])
                result.meta = dict(user.meta)
                user.replace_all_uses_with(result)
                graph.erase_node(user)
        if tail.users:
            constructor = list if tail.target is torch.ops.aten.unbind.int else tuple
            outputs = [view(i) for i in range(len(compiled.offsets))]
            tail.replace_all_uses_with(graph.call_function(constructor, (outputs,)))
    for member in reversed(members):
        graph.erase_node(member)


def _insert_split(graph, root, members, recipe, handle, device):
    from .ops import SPLIT_OP

    views = list(dict.fromkeys(member.args[0] for member in members))
    split = views[0].args[0]
    sizes = [recipe.sizes[i] for i in recipe.pieces]
    with graph.inserting_before(members[0]):
        args = (root, handle, recipe.axis, sizes, device)
        outputs = graph.call_function(SPLIT_OP, (*args, True) if recipe.drop_axis else args)
        for i, member in enumerate(members):
            result = graph.call_function(operator.getitem, (outputs, i))
            result.meta = dict(member.meta)
            member.replace_all_uses_with(result)
    for node in [*members, *views, split]:
        if not node.users:
            graph.erase_node(node)


def _insert_transfer(graph, root, tail, compiled, handle, device, parameters=(), index=None):
    import torch
    from .ops import OP, TYPED_OP, INDEX_SELECT_OP, STACK_OP, CONCAT_OP, COPY_OP

    if isinstance(compiled.recipe, CopyRecipe):
        # Keep the factory and every post-write use of its tensor. Only the
        # dead copy_ results and their private views may be erased.
        return graph.call_function(COPY_OP, (root, list(parameters), handle))

    if isinstance(compiled.recipe, PlacementRecipe):
        shape = [d.value for d in compiled.recipe.destination.shape]
        target = CONCAT_OP if isinstance(compiled.recipe, ConcatRecipe) else STACK_OP
        node = graph.call_function(target, ([root, *parameters], handle, shape, torch.device(device)))
        node.meta = dict(tail.meta)
        return node

    size_count = len(compiled.recipe.size_inputs)
    sizes, parameters = parameters[:size_count], parameters[size_count:]
    symbol_nodes = {}
    for source in compiled.symbol_sources:
        if source.operand == 'size':
            symbol_nodes[source.name] = sizes[source.axis]
            continue
        operand = index if source.operand == 'indices' else root
        symbol_nodes[source.name] = graph.call_function(torch.ops.aten.sym_size.int, (operand, source.axis))

    def binary(function, left, right):
        if isinstance(left, int) and isinstance(right, int):
            return function(left, right)
        return graph.call_function(function, (left, right))

    def emit(value):
        match expression(value):
            case Const(number):
                return number
            case Symbol(name):
                return symbol_nodes[name]
            case Add(lhs, rhs):
                return binary(operator.add, emit(lhs), emit(rhs))
            case Mul(lhs, rhs):
                return binary(operator.mul, emit(lhs), emit(rhs))
            case FloorDiv(lhs, divisor):
                return binary(operator.floordiv, emit(lhs), divisor)
            case Mod(lhs, divisor):
                return binary(operator.mod, emit(lhs), divisor)
        raise RuntimeError("unsupported destination expression")

    symbols = [symbol_nodes[name] for name in compiled.symbols]
    destination = compiled.logical_destination
    out_shape = [emit(dim) for dim in destination.shape]
    out_strides = [emit(dim) for dim in destination.strides]
    if index is not None:
        node = graph.call_function(
            INDEX_SELECT_OP,
            (root, index, handle, symbols, out_shape, out_strides,
             torch.device(device), getattr(torch, destination.dtype)),
        )
    elif compiled.typed:
        # C4: the typed op carries the destination dtype explicitly and its
        # runtime parameters as graph inputs (recipe declaration order).
        if len(parameters) != len(compiled.parameters):
            raise RuntimeError("typed candidate parameters do not match the compiled declarations")
        node = graph.call_function(
            TYPED_OP,
            (root, list(parameters), handle, symbols, out_shape, out_strides,
             torch.device(device), getattr(torch, destination.dtype)),
        )
    else:
        node = graph.call_function(
            OP, (root, handle, symbols, out_shape, out_strides, torch.device(device))
        )
    node.meta = dict(tail.meta)
    return node


__all__ = ("GraphCallable", "RelocBackend", "identity_recipe")
