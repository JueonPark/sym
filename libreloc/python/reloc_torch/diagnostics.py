"""Compilation, binding, execution and fallback counters for the Torch frontend.

Counters are process-local, thread-safe integers. Snapshots are plain copies
that hold no tensor, graph or runtime references.
"""

from collections import Counter, OrderedDict
import threading


COUNTERS = (
    "dynamo_compiles",
    "inductor_compiles",
    "inductor_compile_failures",
    "inductor_executions",
    "fx_matches",
    "artifact_cache_hits",
    "disk_cache_hits",
    "rejection_cache_hits",
    "folded_executions",
    "native_executions",
    "python_executions",
    "triton_executions",
    "custom_executions",
    "torch_executions",
    "plan_compiles",
    "symbol_binds",
    "cache_hits",
    "runtime_executions",
    "typed_executions",
    "typed_payload_bytes",
    "async_h2d_bytes",
    "row_scale_bindings",
    "row_scale_rebinds",
    "row_scale_evictions",
    "row_scale_one_shots",
    "row_scale_kernel_launches",
    "row_scale_copy_calls",
    "row_scale_scratch_peak_bytes",
    "masked_fill_mask_bytes",
    "split_transfers",
    "split_payload_bytes",
    "split_copy_calls",
    "direct_stack_payload_bytes",
    "direct_stack_zero_bytes",
    "compact_stack_payload_bytes",
    "compact_stack_copy_calls",
    "interleave_transfers",
    "interleave_payload_bytes",
    "repeat_transfers",
    "repeat_payload_bytes",
    "broadcast_transfers",
    "broadcast_payload_bytes",
    "unbind_transfers",
    "unbind_payload_bytes",
    "weight_preparations",
    "weight_invalidations",
)


class Diagnostics:
    """Distinguishes Dynamo callbacks, compiler calls, binder calls, cache hits,
    actual dispatches, and reason-coded fallbacks/exclusions/redispatches."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counters = dict.fromkeys(COUNTERS, 0)
        self.fold_failures = Counter()
        self.fallbacks = Counter()
        self.exclusions = Counter()
        self.redispatches = Counter()
        self.dispatches = Counter()
        self.staging_decisions = Counter()
        self.staging_reuse = Counter()
        self._decisions = OrderedDict()
        self._decision_evictions = 0
        self._declines = Counter()
        self._decision_cache = Counter()
        self._admission = False
        self._d2h = dict(selected=None, candidates=[], observed_bytes=0, executions=0)
        self._indexed_h2d = dict(executions=0, chunks=0, last=None)
        self._direct_stack_last = None

    def record_direct_stack(self, payload, plan):
        with self._lock:
            self._counters["direct_stack_payload_bytes"] += payload
            self._counters["direct_stack_zero_bytes"] += plan["zero_bytes"]
            self._direct_stack_last = plan

    def record_async_h2d(self, size):
        with self._lock:
            self._counters['async_h2d_bytes'] += size
            self._counters['runtime_executions'] += 1
            self._counters['native_executions'] += 1
            self._counters['folded_executions'] += 1
            self.dispatches['async_h2d'] += 1

    def record_d2h_plan(self, artifact, selected, rows):
        with self._lock:
            self._d2h.update(selected=selected, candidates=rows, original_cut=artifact.recipe.original_cut,
                             shape=artifact.recipe.shape, scale=artifact.recipe.scale)

    def record_shadow(self, record, cache):
        return self.record_decision(record, cache, admission=False)

    def record_decision(self, record, cache, *, admission):
        key = record["decision_id"]
        with self._lock:
            self._admission = admission
            if admission:
                self._decision_cache[record["decision_cache"]] += 1
                if record["action"] == "keep_fx":
                    self._declines[record["reason"]] += 1
            if len(self._decisions) == 128:
                self._decisions.popitem(last=False)
                self._decision_evictions += 1
            self._decisions[key] = dict(record, artifact_cache=cache)
        return key

    def record_d2h(self, row, observed, decision_id=None):
        with self._lock:
            if decision_id is not None and decision_id in self._decisions:
                actual = self._decisions[decision_id]["observed"]
                actual["row_id"] = row["id"]
                dispatches = actual["dispatches"]
                impl = row["implementation"]
                dispatches[impl] = dispatches.get(impl, 0) + 1
                actual["executions"] += 1
                actual["bytes"] += observed
            self._d2h['observed_bytes'] += observed
            self._d2h['executions'] += 1
            self._counters['runtime_executions'] += 1
            self._counters['folded_executions'] += 1
            impl = row['implementation']
            self._counters['triton_executions' if impl == 'triton_pack' else 'torch_executions'] += 1
            self.dispatches[impl] += 1

    def record_staging(self, decisions):
        """Count scalar policy explanations without retaining per-call data."""
        with self._lock:
            for row in decisions:
                self.staging_decisions[f"{row['memory_kind']}:{row['reason']}"] += 1
                self.staging_reuse["reused" if row['reused'] else "allocated"] += 1

    def increment(self, name, amount=1):
        with self._lock:
            if name not in self._counters:
                raise KeyError(name)
            self._counters[name] += amount

    def record_fold_failure(self, reason):
        with self._lock:
            self.fold_failures[str(reason)] += 1
            self.exclusions[str(reason)] += 1

    def record_execution(self, kind, *, fx_region):
        """Count verified results for the native relocation adapter."""
        if kind not in ("native", "python", "triton", "torch"):
            kind = "custom"
        with self._lock:
            self._counters[kind + "_executions"] += 1
            if fx_region and kind == "native":
                self._counters["folded_executions"] += 1

    def record_cache_hit(self, source):
        with self._lock:
            if source != "disk":
                self._counters["cache_hits"] += 1  # historical in-memory lookups
            if source == "rejection":
                self._counters["rejection_cache_hits"] += 1
            else:
                self._counters["artifact_cache_hits"] += 1
                if source == "disk":
                    self._counters["disk_cache_hits"] += 1

    def record_fallback(self, reason, decision_id=None):
        with self._lock:
            if decision_id is not None and decision_id in self._decisions:
                counts = self._decisions[decision_id]["observed"]["fallbacks"]
                counts[reason] = counts.get(reason, 0) + 1
            self.fallbacks[str(reason)] += 1

    def record_exclusion(self, reason):
        with self._lock:
            self.exclusions[str(reason)] += 1

    def record_redispatch(self, reason):
        with self._lock:
            self.redispatches[str(reason)] += 1

    def record_row_group(self, report):
        """Record a completed single-weight conversion from native group counters."""
        item, = report["items"]
        self.record_dispatch(item)
        with self._lock:
            self._counters["row_scale_kernel_launches"] += report["kernel_launches"]
            self._counters["row_scale_copy_calls"] += report["copy_calls"]
            key = "row_scale_scratch_peak_bytes"
            self._counters[key] = max(self._counters[key], report["scratch_peak_bytes"])

    def record_indexed_h2d(self, policy, report):
        """Keep one scalar schedule snapshot even when the input shape varies."""
        last = dict(mode=policy.mode if policy else "legacy",
                    chunk_size=policy.chunk_size if policy else None,
                    buffers=policy.buffers if policy else None,
                    host_pipeline=report["host_pipeline"], host_chunks=report["host_chunks"],
                    host_chunk_bytes=report["host_chunk_bytes"], host_buffers=report["host_buffers"])
        if "indexed_decision" in report:
            last["decision"] = report["indexed_decision"]
        with self._lock:
            self._indexed_h2d["executions"] += 1
            self._indexed_h2d["chunks"] += last["host_chunks"]
            self._indexed_h2d["last"] = last

    def record_dispatch(self, report):
        """Aggregate an R3 typed dispatch report: the implementation that ran
        and the bytes it moved (scalars only; the report holds no tensors)."""
        with self._lock:
            self._counters["typed_executions"] += 1
            self._counters["typed_payload_bytes"] += int(report.get("payload_bytes_transferred", 0))
            self.dispatches[str(report.get("implementation"))] += 1

    def snapshot(self):
        with self._lock:
            from copy import deepcopy
            result = dict(self._counters)
            result['d2h_bytes'] = deepcopy(self._d2h)
            if self._decisions:
                report = dict(decisions=deepcopy(list(self._decisions.values())),
                              evictions=self._decision_evictions)
                if self._admission:
                    report.update(declines=dict(self._declines), lookups=dict(self._decision_cache))
                result["d2h_admission" if self._admission else "d2h_shadow"] = report
            result["fold_failures"] = dict(self.fold_failures)
            result["fallbacks"] = dict(self.fallbacks)
            result["exclusions"] = dict(self.exclusions)
            result["redispatches"] = dict(self.redispatches)
            result["dispatches"] = dict(self.dispatches)
            result["staging_decisions"] = dict(self.staging_decisions)
            result["staging_reuse"] = dict(self.staging_reuse)
            result["indexed_h2d"] = deepcopy(self._indexed_h2d)
            result["direct_stack_last"] = deepcopy(self._direct_stack_last)
        return result


__all__ = ("COUNTERS", "Diagnostics")
