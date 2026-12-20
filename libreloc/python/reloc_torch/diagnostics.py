"""Compilation, binding, execution and fallback counters for the Torch frontend.

Counters are process-local, thread-safe integers. Snapshots are plain copies
that hold no tensor, graph or runtime references.
"""

from collections import Counter
import threading


COUNTERS = (
    "dynamo_compiles",
    "inductor_compiles",
    "inductor_compile_failures",
    "inductor_executions",
    "plan_compiles",
    "symbol_binds",
    "cache_hits",
    "runtime_executions",
    "region_bytes",
    "index_prepare_ns",
    "index_bytes",
    "typed_executions",
    "typed_payload_bytes",
    "weight_preparations",
    "weight_invalidations",
)


class Diagnostics:
    """Distinguishes Dynamo callbacks, compiler calls, binder calls, cache hits,
    actual dispatches, and reason-coded fallbacks/exclusions/redispatches."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counters = dict.fromkeys(COUNTERS, 0)
        self.fallbacks = Counter()
        self.exclusions = Counter()
        self.redispatches = Counter()
        self.dispatches = Counter()
        self.staging_decisions = Counter()
        self.staging_reuse = Counter()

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

    def record_fallback(self, reason):
        with self._lock:
            self.fallbacks[str(reason)] += 1

    def record_exclusion(self, reason):
        with self._lock:
            self.exclusions[str(reason)] += 1

    def record_redispatch(self, reason):
        with self._lock:
            self.redispatches[str(reason)] += 1

    def record_region(self, implementation, transferred):
        with self._lock:
            self._counters["runtime_executions"] += 1
            self._counters["region_bytes"] += transferred
            self.dispatches[implementation] += 1

    def record_dispatch(self, report):
        """Aggregate an R3 typed dispatch report: the implementation that ran
        and the bytes it moved (scalars only; the report holds no tensors)."""
        with self._lock:
            self._counters["typed_executions"] += 1
            self._counters["typed_payload_bytes"] += int(report.get("payload_bytes_transferred", 0))
            self.dispatches[str(report.get("implementation"))] += 1

    def snapshot(self):
        with self._lock:
            result = dict(self._counters)
            result["fallbacks"] = dict(self.fallbacks)
            result["exclusions"] = dict(self.exclusions)
            result["redispatches"] = dict(self.redispatches)
            result["dispatches"] = dict(self.dispatches)
            result["staging_decisions"] = dict(self.staging_decisions)
            result["staging_reuse"] = dict(self.staging_reuse)
        return result


__all__ = ("COUNTERS", "Diagnostics")
