"""Exact completed costs for compiler-derived single-member H2D groups."""
from contextlib import contextmanager
import hashlib
import json
from threading import local
import weakref

from .placement import PlacementProfile, _context


LAYOUT_CPU = 'prepared.v1/h2d/layout_cpu'
LAYOUT_CUDA = 'prepared.v1/h2d/layout_cuda'
TYPED_CPU = 'typed.v1/h2d/cpu_reference'


class PreparedPlacement:
    """Opt-in row policy after the ordinary byte and reuse admission checks."""

    def __init__(self, profile=None, *, context=None):
        self.profile = profile
        if context is None:
            context = dict(cpu_load='unknown', gpu_load='unknown', overlap='none')
        self._context = context if callable(context) else _context(context)
        self._local = local()

    @property
    def profile(self):
        return self._profile

    @profile.setter
    def profile(self, value):
        if value is not None and not isinstance(value, PlacementProfile):
            raise TypeError('prepared placement requires a PlacementProfile')
        self._profile = value

    @contextmanager
    def force(self, implementation_id):
        """Force one eligible stable ID in this thread, for calibration."""
        if not isinstance(implementation_id, str) or not implementation_id:
            raise ValueError('expected a prepared implementation ID')
        previous = getattr(self._local, 'forced', None)
        self._local.forced = implementation_id
        try:
            yield self
        finally:
            self._local.forced = previous


def _family(plan, bindings, revision):
    # Parameter data is part of the identity but never part of the report.
    values = [(name, dtype, dims, hashlib.sha256(data).hexdigest())
              for name, dtype, dims, data in revision]
    key = [hashlib.sha256(plan).hexdigest(), sorted(bindings.items()), values]
    return 'prepared.v1/' + hashlib.sha256(json.dumps(key).encode()).hexdigest()


def _capacity(resources):
    stats = resources.stats()
    typed = stats['typed']
    # Layout and typed prepared groups both use the typed scratch owner.
    return (stats['generation'], typed['context_creations'], typed['evictions'],
            typed['device_allocations'], typed['host_allocations'], typed['frees'],
            typed['device_bytes'], typed['host_bytes'])


class PreparedRows:
    """Bound catalog and one guarded decision per specialization, no tensor owners."""

    def __init__(self, compiled, bindings, snapshots, revision, execution, policy):
        import pyreloc
        self.family = _family(compiled.plan_bytes, bindings, revision)
        self.execution = dict(execution, endpoint='prepared_h2d.v1',
                              cache_specializations=policy.cache_specializations,
                              reuse_groups=policy.reuse_groups)
        self.excluded = {}
        if compiled.typed:
            self.bound = pyreloc.bind_typed(compiled.decoded_plan, bindings, snapshots)
            catalog = pyreloc.query_capability(self.bound, 'h2d', 'cuda')
            self.excluded.update((r['id'], r['reason']) for r in catalog['excluded'])
            self.incumbent = TYPED_CPU
            self.wires = {r['id']: r['wire_bytes'] for r in catalog['eligible']}
            self.scratch = {r['id']: r['device_temp_bytes'] for r in catalog['eligible']}
        else:
            self.bound = compiled.bind_layout(bindings)
            self.incumbent = LAYOUT_CPU
            self.wires = {LAYOUT_CPU: self.bound.total_bytes}
            self.scratch = {LAYOUT_CPU: 0}
            if self.bound.device_layout_eligible:
                self.wires[LAYOUT_CUDA] = self.bound.total_bytes
                self.scratch[LAYOUT_CUDA] = self.bound.total_bytes
            else:
                self.excluded[LAYOUT_CUDA] = 'device_layout_unavailable'
        limits = execution['resource_limits']
        limit = limits['max_typed_live_bytes']
        if limit:
            for row, size in self.scratch.items():
                if size > limit // limits['max_typed_contexts']:
                    self.excluded[row] = 'typed_scratch_limit'
        self.paths = {k: 'sym_cpu' if k == self.incumbent else 'sym_gpu' for k in self.wires}
        self._warm = self._key = self._record = None

    def choose(self, selector, owner, source):
        stamp = _capacity(owner._resources)
        context = _context(selector._context() if callable(selector._context) else selector._context)
        profile = selector.profile
        forced = getattr(selector._local, 'forced', None)
        if forced is not None and (forced not in self.wires or forced in self.excluded):
            raise ValueError(f'{forced} is not qualified for prepared H2D')
        reason = 'forced' if forced else ('no_profile' if profile is None
                                          else profile._mismatch(owner.device, self.execution))
        key = (stamp, self._warm, context, forced, reason, weakref.ref(profile) if profile else None)
        if self._key == key:
            return dict(self._record, cache_hit=True), stamp
        states = {}
        device, host = stamp[-2:]
        for row, scratch in self.scratch.items():
            # Growth is a proven deficit, not an inference from input size alone.
            if self._warm == (stamp, row):
                states[row] = 'warm'
            elif (device or host) and (scratch > device or
                    (row == self.incumbent and self.wires[row] > host)):
                states[row] = 'growth'
            else:
                states[row] = 'cold'
        decision = None
        selected = forced or self.incumbent
        if reason is None:
            decision = profile._select(self.family, tuple(source.shape), tuple(source.stride()), context,
                states, self.wires, {k: k for k in self.wires}, self.excluded, self.scratch,
                self.incumbent, paths=self.paths)
            selected, reason = decision['selected_id'], decision['reason']
        rows = [dict(id=k, path=self.paths[k], wire_bytes=wire, device_bytes=self.scratch[k],
                     state=states[k], exclusion=self.excluded.get(k)) for k, wire in self.wires.items()]
        self._record = dict(family=self.family, shape=list(source.shape), strides=list(source.stride()),
            context=context, execution=self.execution, selected_id=selected, reason=reason,
            resource_state=states[selected], rows=rows, exclusions=self.excluded, cost_decision=decision)
        self._key = key
        return dict(self._record, cache_hit=False), stamp

    def recheck(self, owner, stamp):
        if stamp != _capacity(owner._resources):
            raise RuntimeError('stale prepared resources: owner generation or capacity changed')

    def succeeded(self, owner, before, selected):
        after = _capacity(owner._resources)
        if before[0] == after[0] and any(after[-2:]):
            self._warm = (after, selected)
