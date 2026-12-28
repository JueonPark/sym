"""Completed-call placement, separate from pinned/pageable allocation policy.

Profiles rank a closed set of semantically qualified implementations. They
contain scalar measurements, never code, tensors or permission to change a
recipe. Missing or incompatible evidence chooses the saved native region.
No device utilization polling, calibration, or speculative execution occurs
on the selection path. Applications supply load/overlap context explicitly.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading

from .recipe import Cast, Transpose
from .storage import ELEMENT_BYTES

FORMAT = 'sym.completed-placement/1'
PATHS = ('native', 'torch_cpu', 'torch_gpu', 'sym_cpu', 'sym_gpu')


@lru_cache(maxsize=256)
def family(recipe):
    """Only parameter-free dense permutations and C1 casts are replay-qualified.

    Other recipes retain the existing runtime. In particular we neither
    approximate quantization nor move a pad across a value transformation.
    """
    ops = []
    for op in recipe.operations:
        if isinstance(op, Transpose):
            ops.append(('transpose', op.perm))
        elif isinstance(op, Cast):
            ops.append(('cast', op.dtype, op.policy))
        else:
            return None
    return json.dumps((recipe.direction, recipe.source.dtype,
        recipe.destination.dtype, len(recipe.source.shape), ops), separators=(',', ':'))


@lru_cache(maxsize=256)
def candidates(recipe):
    if family(recipe) is None:
        return ()
    rows = ['native', 'torch_cpu', 'torch_gpu', 'sym_cpu']
    if recipe.typed and len(recipe.source.shape) <= 8:
        rows.append('sym_gpu')
    return tuple(rows)


def gpu_implementation(recipe):
    stages = sum(isinstance(op, Cast) for op in recipe.operations)
    if recipe.direction == 'd2h':
        return f'cuda_stages_then_cpu@{stages}'
    return 'cuda_relocate_f32' if recipe.source.dtype == 'float32' else 'cpu_stages_cuda_stages@0'


def _routes(compiled, source, eligible, execution):
    """Map each qualified frontend path to one concrete executable row."""
    import pyreloc
    recipe = compiled.recipe
    ids = {p: f'placement.v1/{recipe.direction}/{p}' for p in eligible}
    excluded, scratch = {}, {}
    if recipe.typed and 'sym_cpu' in eligible:
        bound = pyreloc.bind_typed(compiled.decoded_plan, compiled.bind_values(source), {})
        capability = pyreloc.query_capability(bound, recipe.direction, 'cuda')
        available = {r['implementation']: r for r in capability['eligible']}
        limits = execution.get('resource_limits') or {}
        # The owner splits its live byte budget across contexts. Device
        # temporaries alone can rule out a row before staging is allocated.
        limit = limits.get('max_typed_live_bytes', 0)
        slots = limits.get('max_typed_contexts', 1)
        reasons = {r['implementation']: r['reason'] for r in capability['excluded']}
        for path, label in (('sym_cpu', 'cpu_reference'), ('sym_gpu', gpu_implementation(recipe))):
            if path in ids:
                if label in available:
                    ids[path] = available[label]['id']
                    scratch[path] = available[label]['device_temp_bytes']
                    if limit and scratch[path] > limit // slots:
                        excluded[path] = 'typed_scratch_limit'
                else:
                    excluded[path] = reasons.get(label, 'implementation_unavailable')
    return ids, excluded, scratch


def wire_bytes(recipe, shape, path):
    if path == 'native':
        # The saved Torch graph is intentionally opaque to this policy. For
        # casts, qualify its wire accounting with the explicit CPU replay.
        # Native is therefore only eligible for dtype-preserving recipes.
        dtype = recipe.source.dtype
    elif path in ('torch_gpu', 'sym_gpu'):
        dtype = recipe.source.dtype if recipe.direction == 'h2d' else recipe.destination.dtype
    else:
        dtype = recipe.destination.dtype if recipe.direction == 'h2d' else recipe.source.dtype
    return math.prod(shape) * ELEMENT_BYTES[dtype]


@lru_cache(maxsize=8)
def _hardware(device, require_locality=True):
    """Cold-only discovery. Affinity and Torch thread settings are checked live."""
    import torch
    import pyreloc
    info = Path('/proc/cpuinfo').read_text()
    cpu = next((s.split(':', 1)[1].strip() for s in info.splitlines() if s.startswith('model name')), '')
    flags = next((s.split(':', 1)[1].strip() for s in info.splitlines() if s.startswith('flags')), '')
    props = torch.cuda.get_device_properties(device)
    devices = subprocess.check_output([
        'nvidia-smi', '--query-gpu=uuid,driver_version,pci.bus_id,pcie.link.gen.max,pcie.link.width.max',
        '--format=csv,noheader,nounits'], text=True, timeout=5)
    topology = next(line.split(', ') for line in devices.splitlines()
                    if line.split(', ')[0].removeprefix('GPU-') == str(props.uuid).removeprefix('GPU-'))
    pci = topology[2].lower()
    pci = pci[-12:]
    sysfs = Path('/sys/bus/pci/devices') / pci
    extension = Path(pyreloc._pyreloc.__file__)

    def locality(name):
        # WSL can expose a physical GPU bus ID without its host sysfs tree.
        try:
            return (sysfs / name).read_text().strip()
        except FileNotFoundError:
            if require_locality:
                raise
            return None

    library = Path(pyreloc.__file__).parents[2] / 'libreloc/libreloc_runtime.so'
    # Installed wheels may carry the shared library beside the extension.
    if not library.exists():
        libraries = list(Path(pyreloc.__file__).parents[1].rglob('libreloc_runtime.so*'))
        library = libraries[0] if libraries else extension
    return dict(cpu=cpu, cpu_flags=flags, torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=props.name, gpu_uuid=str(props.uuid), capability=[props.major, props.minor],
        driver=topology[1], pci_bus=pci, pcie_max=topology[3:],
        gpu_numa=locality('numa_node'),
        gpu_local_cpus=locality('local_cpulist'),
        native_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
        frontend_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in
            sorted(Path(__file__).parent.glob('*.py')))).hexdigest())


def hardware(device, *, require_locality=True):
    import torch
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return dict(_hardware(str(device), require_locality), affinity=sorted(os.sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_environment={k:os.environ.get(k) for k in
                    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_WAIT_POLICY', 'GOMP_SPINCOUNT')})


def _context(value):
    value = dict(value)
    if set(value) != {'cpu_load', 'gpu_load', 'overlap'}:
        raise ValueError('placement context requires cpu_load, gpu_load, overlap')
    if any(value[k] not in ('unknown', 'idle', 'busy') for k in ('cpu_load', 'gpu_load')):
        raise ValueError('load must be unknown, idle or busy')
    if value['overlap'] not in ('none', 'cpu_h2d', 'consumer'):
        raise ValueError('overlap must be none, cpu_h2d or consumer')
    return value


class PlacementProfile:
    """Owned, versioned observations of the entire completed call in ms.

    Each observation contains family, shape, strides, path, wire_bytes,
    resource_state (cold/warm, also growth for prepared groups), context and
    completed_ms. Shared selection requires exact evidence. Legacy prediction
    interpolates within measured per-axis bounds using the four closest
    shapes in log2 extent space, with inverse-square distance weights.
    """
    def __init__(self, *, hardware, execution, observations):
        self._hardware = json.loads(json.dumps(hardware))
        self._execution = json.loads(json.dumps(execution))
        self._observations = json.loads(json.dumps(observations))
        if len(self._observations) > 4096:
            raise ValueError('placement profile exceeds 4096 observations')
        self._index = {}
        for row in self._observations:
            shape = row['shape']
            if (not shape or len(shape) > 8 or any(type(n) is not int or n < 1 for n in shape)
                    or row['path'] not in PATHS or (row['resource_state'] not in ('cold', 'warm')
                        and not (row['resource_state'] == 'growth' and row['family'].startswith('prepared.v1/')))
                    or not math.isfinite(row['completed_ms']) or row['completed_ms'] <= 0
                    or type(row['wire_bytes']) is not int or row['wire_bytes'] <= 0):
                raise ValueError('invalid placement observation')
            strides, stride = [], 1
            for size in reversed(shape):
                strides.insert(0, stride)
                stride *= size
            if row['strides'] != strides:
                raise ValueError('placement observations require dense row-major strides')
            context = _context(row['context'])
            key = (row['family'], row['path'], row['resource_state'], json.dumps(context, sort_keys=True))
            self._index.setdefault(key, []).append(row)

    @property
    def hardware(self):
        return json.loads(json.dumps(self._hardware))

    @property
    def execution(self):
        return json.loads(json.dumps(self._execution))

    def to_dict(self):
        return json.loads(json.dumps(dict(format=FORMAT, hardware=self._hardware,
            execution=self._execution, observations=self._observations)))

    @classmethod
    def from_dict(cls, value):
        if value.get('format') != FORMAT:
            raise ValueError('incompatible completed-placement profile format')
        return cls(hardware=value['hardware'], execution=value['execution'], observations=value['observations'])

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2)+'\n')

    def _mismatch(self, device, execution):
        try:
            current = hardware(device, require_locality=False)
        except (OSError, RuntimeError, ValueError, StopIteration, subprocess.SubprocessError):
            return 'profile_hardware_unavailable'
        if current != self._hardware:
            return 'profile_hardware_mismatch'
        if execution != self._execution:
            return 'profile_execution_mismatch'
        return None

    def _select(self, identity, shape, strides, context, states, wires, ids, excluded, scratch, fallback,
                *, paths=None):
        """Adapt measured intervals to the shared evaluator. Never interpolate here."""
        import pyreloc
        target = json.dumps((self._hardware, self._execution, context), sort_keys=True)
        binding = pyreloc.PlacementBinding(json.dumps((identity, shape, strides)),
                                           hashlib.sha256(target.encode()).hexdigest())
        rows, evidence = [], []
        for path, row_id in ids.items():
            state, wire = states[path], wires[path]
            rows.append(pyreloc.PlacementRow(row_id, state, wire, excluded.get(path), scratch.get(path, 0)))
            if path in excluded:
                continue
            label = paths[path] if paths is not None else path
            key = (identity, label, state, json.dumps(context, sort_keys=True))
            for row in self._index.get(key, ()):
                if (row.get('implementation_id') != row_id or tuple(row['shape']) != shape or
                        tuple(row['strides']) != strides or row['wire_bytes'] != wire):
                    continue
                lo, hi = row.get('lower_ms'), row.get('upper_ms')
                sample = row.get('evidence_id')
                if (not isinstance(sample, str) or
                        any(type(x) not in (int, float) for x in (lo, row['completed_ms'], hi))):
                    continue
                evidence.append(pyreloc.CompletedCost(
                    binding.context(state, wire), row_id, sample, lower_us=1000*lo,
                    median_us=1000*row['completed_ms'], upper_us=1000*hi))
        return binding.select(ids[fallback], rows, evidence)

    def predict(self, identity, shape, path, state, context, wire):
        rows = self._index.get((identity, path, state, json.dumps(context, sort_keys=True)), ())
        rows = [r for r in rows if len(r['shape']) == len(shape)
                and r['wire_bytes'] * math.prod(shape) == wire * math.prod(r['shape'])]
        if not rows:
            return None
        if any(n < min(r['shape'][i] for r in rows) or n > max(r['shape'][i] for r in rows)
               for i, n in enumerate(shape)):
            return None
        points = sorted((sum(abs(math.log2(n/m)) for n,m in zip(shape,r['shape'])), r['completed_ms']) for r in rows)
        if points[0][0] == 0:
            exact = sorted(ms for distance, ms in points if distance == 0)
            return exact[len(exact)//2]
        if points[0][0] > 2:
            return None
        points = points[:4]
        weights = [1/(d*d) for d, _ in points]
        return sum(w*ms for w,(_,ms) in zip(weights,points))/sum(weights)


class PlacementPolicy:
    """Opt-in per-call selection; no calibration or source reads at selection.

    A callable context can supply scheduler load changes. Unknown/mismatched
    contexts conservatively keep native Torch. ``force(path)`` is a thread-local
    qualification/calibration override, still constrained by recipe capability.
    Observed successful paths are tracked in a bounded cache; a cleared native
    resource owner invalidates warm assumptions. Profiles describe blocking
    calls only and are not installed in asynchronous/grouped APIs.
    """
    def __init__(self, profile=None, *, context=None, capacity=128, evaluator='legacy'):
        if profile is not None and not isinstance(profile, PlacementProfile):
            raise TypeError('profile must be PlacementProfile or None')
        if type(capacity) is not int or capacity < 1:
            raise ValueError('capacity must be positive')
        if evaluator not in ('legacy', 'shared'):
            raise ValueError("evaluator must be 'legacy' or 'shared'")
        self._shared = evaluator == 'shared'
        self.profile, self.capacity = profile, capacity
        self._context = context if context is not None else dict(cpu_load='unknown', gpu_load='unknown', overlap='none')
        if not callable(self._context):
            self._context = _context(self._context)
        self._pid = os.getpid()
        self._seen, self._counts = OrderedDict(), Counter()
        self._predictions = OrderedDict()
        self._cached_profile = profile
        self._execution = None
        self._execution_key = None
        self._lock, self._local = threading.Lock(), threading.local()
        self._last = None

    def _check(self):
        if os.getpid() != self._pid:
            raise RuntimeError('process_mismatch: placement policy belongs to another process')

    @contextmanager
    def force(self, path):
        self._check()
        if path not in PATHS:
            raise ValueError('unknown placement path')
        previous = getattr(self._local, 'forced', None)
        self._local.forced = path
        try:
            yield self
        finally:
            self._local.forced = previous

    def stats(self):
        self._check()
        with self._lock:
            return dict(choices=dict(self._counts), cached_paths=len(self._seen),
                        last=json.loads(json.dumps(self._last)))

    def choose(self, compiled, source, device, runtime):
        self._check()
        runtime._require_open()
        recipe = compiled.recipe
        identity = family(recipe)
        if identity is None:
            if getattr(self._local, 'forced', None) is not None:
                raise ValueError('forced placement is not qualified for this recipe')
            with self._lock:
                self._counts['legacy:unsupported_recipe'] += 1
            return None
        context = _context(self._context() if callable(self._context) else self._context)
        shape, strides = tuple(source.shape), tuple(source.stride())
        import torch
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        execution, epoch, retained = runtime.placement_configuration()
        with self._lock:
            if execution != self._execution:
                self._execution = execution
                self._execution_key = json.dumps(execution, sort_keys=True)
            execution_key = self._execution_key
        cuda_device = device if recipe.direction == 'h2d' else source.device
        key = (identity, shape, strides, str(cuda_device), execution_key,
               (context['cpu_load'], context['gpu_load'], context['overlap']), epoch)
        eligible = candidates(recipe)
        import pyreloc
        if not pyreloc.cuda_enabled:
            eligible = tuple(p for p in eligible if not p.startswith('sym'))
        # For typed recipes, the controlled CPU replay provides native Torch
        # semantics with explicitly known wire precision; the opaque original
        # might perform a combined dtype/device copy using another wire dtype.
        if recipe.typed:
            eligible = tuple(p for p in eligible if p != 'native')
        fallback = 'torch_cpu' if recipe.typed else 'native'
        choice, reason, predictions, states = fallback, 'no_profile', {}, {}
        stamp = runtime.placement_capacity(recipe.typed) if self._shared and retained and any(
            p.startswith('sym') for p in eligible) else None
        with self._lock:
            for path in eligible:
                seen = (key, path) in self._seen
                if path.startswith('sym'):
                    seen = seen and retained and self._seen[key, path] == stamp
                states[path] = 'warm' if seen else 'cold'
        forced = getattr(self._local, 'forced', None)
        if self._shared:
            return self._choose_shared(compiled, source, key, cuda_device, execution, context,
                                       eligible, states, fallback, forced)
        if forced is not None:
            if forced not in eligible:
                raise ValueError(f'placement {forced} is not qualified for this recipe')
            choice, reason = forced, 'forced'
        elif self.profile is not None:
            try:
                current_hardware = hardware(cuda_device)
            except (OSError, RuntimeError, ValueError, StopIteration, subprocess.SubprocessError):
                current_hardware = None
            if current_hardware is None:
                reason = 'profile_hardware_unavailable'
            elif self.profile._hardware != current_hardware:
                reason = 'profile_hardware_mismatch'
            elif self.profile._execution != execution:
                reason = 'profile_execution_mismatch'
            else:
                prediction_key = (key, tuple(states.items()))
                with self._lock:
                    if self._cached_profile is not self.profile:
                        self._predictions.clear()
                        self._cached_profile = self.profile
                    predictions = self._predictions.get(prediction_key)
                    if predictions is not None:
                        self._predictions.move_to_end(prediction_key)
                if predictions is None:
                    predictions = {}
                    for path in eligible:
                        estimate = self.profile.predict(identity, shape, path, states[path], context,
                                                        wire_bytes(recipe, shape, path))
                        if estimate is not None:
                            predictions[path] = estimate
                    with self._lock:
                        self._predictions[prediction_key] = predictions
                        while len(self._predictions) > self.capacity:
                            self._predictions.popitem(last=False)
                if fallback not in predictions:
                    reason = 'profile_missing_native_coverage'
                else:
                    choice = min(predictions, key=predictions.get)
                    reason = 'lowest_completed_cost'
        record = dict(family=identity, shape=list(shape), strides=list(strides), path=choice,
            wire_bytes=wire_bytes(recipe, shape, choice), resource_state=states[choice],
            context=context, reason=reason, predicted_ms=predictions,
            unprofiled_paths=[p for p in eligible if p not in predictions])
        with self._lock:
            self._last = record
            self._counts[f'{choice}:{reason}'] += 1
        return choice, key, record

    def _choose_shared(self, compiled, source, key, device, execution, context,
                       eligible, states, fallback, forced):
        identity, shape, strides = key[:3]
        profile = self.profile
        reason = 'no_profile'
        if forced is not None:
            reason = 'forced'
        elif profile is not None:
            reason = profile._mismatch(device, execution)

        lookup = (key, tuple(states.items()), reason, forced)
        with self._lock:
            if self._cached_profile is not profile:
                self._predictions.clear()
                self._cached_profile = profile
            result = self._predictions.get(lookup)
            if result is not None:
                self._predictions.move_to_end(lookup)
        hit = result is not None
        if not hit:
            ids, excluded, scratch = _routes(compiled, source, eligible, execution)
            wires = {p: wire_bytes(compiled.recipe, shape, p) for p in eligible}
            choice, decision, predictions = forced or fallback, None, {}
            if choice not in ids or choice in excluded:
                raise ValueError(f'placement {choice} is not qualified for this recipe')
            if reason is None:
                decision = profile._select(identity, shape, strides, context, states, wires,
                                           ids, excluded, scratch, fallback)
                paths = {v: k for k, v in ids.items()}
                choice, reason = paths[decision['selected_id']], decision['reason']
                predictions = {paths[r['id']]: r['estimate']['median_us']/1000
                               for r in decision['rows'] if r['estimate'] and
                               r['estimate']['status'] == 'known'}
            result = dict(family=identity, shape=list(shape), strides=list(strides), path=choice,
                          implementation_id=ids[choice], wire_bytes=wires[choice],
                          resource_state=states[choice], context=context, reason=reason,
                          predicted_ms=predictions, cost_decision=decision, exclusions=excluded,
                          unprofiled_paths=[p for p in eligible if p not in predictions and p not in excluded])
            with self._lock:
                if self._cached_profile is profile:
                    self._predictions[lookup] = result
                    while len(self._predictions) > self.capacity:
                        self._predictions.popitem(last=False)
        record = dict(result, cache_hit=hit)
        with self._lock:
            self._last = record
            self._counts[f"{record['path']}:{record['reason']}"] += 1
        return record['path'], key, record

    def succeeded(self, decision, runtime):
        choice, key, record = decision
        # AUTO may have created its owner during this call.
        _, epoch, retained = runtime.placement_configuration()
        if self._shared and key[-1] != epoch:
            return
        key = (*key[:-1], epoch)
        stamp = None
        if self._shared and retained and choice.startswith('sym'):
            stamp = runtime.placement_capacity(record['implementation_id'].startswith('typed.v1/'))
        with self._lock:
            self._seen[key,choice] = stamp
            self._seen.move_to_end((key,choice))
            while len(self._seen) > self.capacity:
                self._seen.popitem(last=False)


def replay(recipe, source, device, path):
    """Fresh, completed CPU- or GPU-transform Torch execution of the recipe."""
    import torch

    transform_device = torch.device('cpu') if path == 'torch_cpu' else (
        torch.device(device) if recipe.direction == 'h2d' else source.device)
    value = source.to(transform_device)
    for op in recipe.operations:
        if isinstance(op, Transpose):
            value = value.permute(op.perm)
        else:
            value = value.to(getattr(torch, op.dtype))
    value = value.contiguous().to(device)
    cuda_device = device if recipe.direction == 'h2d' else source.device
    torch.cuda.current_stream(cuda_device).synchronize()
    return value
