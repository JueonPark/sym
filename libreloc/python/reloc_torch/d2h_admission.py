"""Opt-in, static D2H admission and per-registration guards."""
from collections import OrderedDict
from dataclasses import dataclass
import os
import threading
from uuid import uuid4

import pyreloc

from . import d2h
from .d2h_profile import digest
from .d2h_shadow import D2HComparison


@dataclass(frozen=True)
class D2HAdmission(D2HComparison):
    """Apply completed-cost decisions before lowering a blocking byte conversion."""


@dataclass(frozen=True)
class Guard:
    device: object
    resources: tuple
    capability: str
    provider: str
    threads: int
    interop: int
    affinity: tuple
    forced: bool

    def check(self, x, runtime):
        import torch

        if x.device != self.device:
            return "d2h_device"
        if not runtime.available or runtime.capability_identity != self.capability:
            return "d2h_capability"
        if runtime.d2h_resource_state() != self.resources:
            return "d2h_resources"
        if self.provider == "triton_pack" and not d2h.triton_available():
            return "d2h_provider"
        if not self.forced:
            if (not torch.is_inference_mode_enabled() or torch.get_num_threads() != self.threads
                    or torch.get_num_interop_threads() != self.interop
                    or tuple(sorted(os.sched_getaffinity(0))) != self.affinity
                    or torch.cuda.current_stream(x.device).cuda_stream == 0):
                return "d2h_context"
        return None


class DecisionCache:
    """Per-backend LRU of native proposals. Entries contain no live bindings."""

    def __init__(self, capacity):
        self.capacity = capacity
        self._lock = threading.Lock()
        self._entries = OrderedDict()
        self._evictions = 0

    def stats(self):
        with self._lock:
            return dict(entries=len(self._entries), evictions=self._evictions)

    def _select(self, key, evaluate):
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key], "hit"
            proposal = evaluate()
            if len(self._entries) == self.capacity:
                self._entries.popitem(last=False)
                self._evictions += 1
            self._entries[key] = proposal
            return proposal, "miss"

    def decide(self, config, artifact, policy, transfer, triton, *, graph, execution,
               source, compiler, runtime):
        device = getattr(source, "device", None)
        program = artifact.program
        pinning = transfer.get("pinning", "auto")
        minimum = transfer.get("min_pinned_bytes")
        options = d2h.selection_options(policy, triton, pinning, minimum)
        rows = program.describe(**options)
        resources = runtime.d2h_resource_state()
        capability = runtime.capability_identity
        plan = artifact.manifest["plan_sha256"]
        profile = config.profile.sha256 if config.profile else None
        forced = policy.force_cut is not None
        decision_cache = "bypass"
        chosen = None
        target = {}
        proposal = None
        status = "bypassed"
        generation, available = resources
        if not available:
            reason = "resources_closed"
        elif forced:
            # Only an explicit measurement control bypasses profitability.
            pick, _ = d2h.choose(artifact, policy, triton=triton, pinning=pinning,
                                  min_pinned_bytes=minimum)
            if pick is not None:
                chosen, = [row for row in rows if all(row[k] == pick[k] for k in
                           ("implementation", "cut", "pinned_bytes")) and not row["reason"]]
            reason = "force_cut" if chosen else "no_eligible_candidate"
        else:
            target = config.target(graph, device, compiler)
            binding = (str(device), str(source.dtype), tuple(source.shape), tuple(source.stride()),
                       source.storage_offset()) if source is not None else None
            catalog = tuple((r["id"], r["revision"], r["reason"]) for r in rows)
            key = (plan, graph, digest(execution), binding, capability, catalog, digest(target),
                   profile, config.state, tuple(sorted(options.items())), resources)

            def evaluate():
                context, evidence, status = config.query(program, graph, execution, target)
                return pyreloc.select(program, context, evidence, **options), status

            (proposal, status), decision_cache = self._select(key, evaluate)
            reason = proposal["reason"]
            if proposal["action"] == "choose":
                # Resolve by stable ID against today's feasible catalog, even on hits.
                chosen, = [row for row in rows if row["id"] == proposal["selected_id"] and not row["reason"]]
        guard = None
        if chosen is not None:
            guard = Guard(device, resources, capability, chosen["implementation"],
                          target.get("torch_threads", 0), target.get("interop_threads", 0),
                          tuple(target.get("affinity", ())), forced)
        record = dict(decision_id=uuid4().hex, phase="compile", decision_cache=decision_cache,
                      graph=graph, plan_sha256=plan, profile_status=status, profile_sha256=profile,
                      target=digest(target) if target else "unknown", state=config.state,
                      execution=digest(execution), resource_generation=generation,
                      action="choose" if chosen else "keep_fx", reason=reason, proposal=proposal,
                      selected_id=chosen["id"] if chosen else None,
                      observed=dict(row_id=None, executions=0, bytes=0, dispatches={}, fallbacks={}))
        return record, chosen, rows, guard
