"""Common guarded execution shared by the custom op and eager interception.

``execute_or_fallback`` is the single boundary between the frontend and the
runtime adapter. Expected rejections (``UnsupportedRecipe``) surface before a
destination is allocated or any work is launched, and run the saved original
region exactly once. Errors raised after the launch decision propagate with
recipe/direction context and never rerun the region. Both branches run with
eager interception suspended so runtime-internal Torch calls and fallbacks are
never re-intercepted.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib
import os
import threading
from typing import Protocol

from . import compat
from .storage import ELEMENT_BYTES, STORAGE_ONLY
from .artifact import UnsupportedRecipe
from .resources import AUTO, TransferResources, _transfer_configuration
from .symbolic import GuardError, expression


_local = threading.local()


class ExecutionError(RuntimeError):
    """A runtime failure after preflight; never a fallback signal."""

    def __init__(self, message, *, direction, handle):
        super().__init__(message)
        self.direction = direction
        self.handle = handle


@dataclass(frozen=True)
class ConcreteDescriptor:
    """Logical output metadata after symbol binding: shape, dense strides, dtype, device."""

    shape: tuple
    strides: tuple
    dtype: str
    device: object


_metadata_snapshot = compat.storage_snapshot


@dataclass(eq=False)
class PreparedCall:
    """Everything a validated invocation retains until completion.

    ``request`` is the runtime adapter's own validated request (R2's
    ``PreparedTransfer`` in production); ``bound`` is the standalone bound plan
    when the adapter binds through pyreloc. A prepared call is single-use and
    rechecks the source metadata immediately before execution.
    """

    compiled: object
    src: object
    bindings: dict
    bound: object
    destination: ConcreteDescriptor
    non_blocking: bool = False
    request: object = None
    # C4: the scalar-only R3 report the adapter attaches after a typed dispatch.
    report: object = None
    staging: tuple = ()
    _snapshot: tuple = field(init=False, repr=False, compare=False)
    _consumed: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._snapshot = _metadata_snapshot(self.src)

    def recheck(self):
        if _metadata_snapshot(self.src) != self._snapshot:
            raise RuntimeError(
                "stale prepared call: source metadata changed after preflight"
            )

    def consume(self):
        if self._consumed:
            raise RuntimeError("prepared call was already executed")
        self._consumed = True


class RuntimeAdapter(Protocol):
    """T3 / R2 bridge contract (shared contracts table)."""

    capability_identity: str

    def preflight(self, compiled, src, device, *, non_blocking=False) -> PreparedCall: ...

    def execute(self, call: PreparedCall): ...


class ExecutionEntry:
    """A compiled recipe, its saved original region, adapter and diagnostics."""

    def __init__(self, *, compiled, original, runtime, diagnostics, symbolic_bindings=(), extent_guards=(), closed_event=None, indexed=False):
        self.compiled = compiled
        self.original = original
        self.runtime = runtime
        self.diagnostics = diagnostics
        self.symbolic_bindings = tuple(symbolic_bindings)
        self.extent_guards = tuple(extent_guards)
        self.indexed = indexed
        self.row_upload = None
        self.handle = None
        self._closed = False
        self._closed_event = closed_event
        self.fx_region = False
        self.forced_plan = None
        self.compact_placement = None
        self.compact_layout = None
        self.fallback_calls = 0
        self._lock = threading.Lock()

    @property
    def direction(self):
        return self.compiled.recipe.direction

    def describe(self):
        return self.handle if self.handle is not None else "unregistered entry"

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed or (self._closed_event is not None and self._closed_event.is_set())

    @closed.setter
    def closed(self, value):
        self._closed = value

    def fallback(self, src, *symbols, parameters=()):
        """Run the saved original region once with T2's ordered scalar arguments
        and, for a typed region, its runtime parameter tensors (C4)."""
        with self._lock:
            self.fallback_calls += 1
        return self.original(src, *self.scalar_arguments(symbols), *parameters)

    def scalar_arguments(self, symbols):
        if not self.symbolic_bindings:
            return ()
        names = self.compiled.symbols
        if len(symbols) != len(names):
            raise RuntimeError(
                f"expected {len(names)} symbol values for {names}, got {len(symbols)}"
            )
        bindings = {name: int(value) for name, value in zip(names, symbols)}
        return tuple(
            expression(expr).evaluate(bindings) for _, expr in self.symbolic_bindings
        )


def interception_suspended():
    return getattr(_local, "depth", 0) > 0


@contextmanager
def suspend_interception():
    """Thread-local, reentrant suspension of eager transfer interception."""
    _local.depth = getattr(_local, "depth", 0) + 1
    try:
        yield
    finally:
        _local.depth -= 1


def source_reason(src):
    """Frontend metadata guard shared by every adapter; ``None`` when admitted.

    ``requires_grad`` excludes a source only while grad mode is enabled: that
    is when execution would be gradient-requiring. Under ``torch.no_grad()``
    parameters and buffers are ordinary dense inputs.
    """
    import torch

    if not compat.is_plain_tensor_or_parameter(src):
        return "tensor_subclass"
    # Runtime admission uses only these live fields. The observation record
    # additionally queries pinning and builds strings/tuples which eligibility
    # never reads; do not make those queries on every request.
    if src.requires_grad and torch.is_grad_enabled():
        return "requires_grad"
    device = src.device
    if (device.type not in ("cpu", "cuda") or
            (device.type == "cpu" and device.index is not None) or
            (device.type == "cuda" and (device.index is None or device.index < 0))):
        return "unsupported_device"
    dtype = compat.dtype_name(src.dtype)
    if dtype not in ELEMENT_BYTES:
        return "unsupported_dtype"
    if src.layout != torch.strided:
        return "unsupported_layout"
    if not src.shape:
        return "unsupported_rank"
    if any(d == 0 for d in src.shape) or src.untyped_storage().nbytes() == 0:
        return "empty_tensor"
    if src.storage_offset() != 0:
        return "storage_offset"
    if not src.is_contiguous():
        return "unsupported_layout"
    if dtype in STORAGE_ONLY:
        if src.is_neg():
            return "unsupported_layout"
        if src.data_ptr() % ELEMENT_BYTES[dtype]:
            return "unaligned_storage"
    return None


def bind_symbols(compiled, src):
    """Exact name-to-value map for ``pyreloc.bind`` from real source metadata."""
    validated = getattr(_local, "validated_binding", None)
    if (validated is not None and validated[0] is compiled and validated[1] is src
            and validated[2] == compat.storage_snapshot(src)):
        return dict(validated[3])
    try:
        return compiled.bind_values(src)
    except GuardError as error:
        raise UnsupportedRecipe(error.reason, str(error)) from error


def load_plan(plan_bytes):
    """Decode the artifact's plan; decoding is cheap and keeps no hidden cache."""
    import pyreloc

    return pyreloc.load_plan(plan_bytes)


def bind_plan(compiled, bindings, *, window_source=None):
    """Bind through the standalone binder; expected rejections become a reason.

    Every call counts as one binder call on the diagnostics of the execution
    currently in preflight (see ``execute_or_fallback``), whatever the adapter
    decides afterwards.
    """
    import pyreloc

    diagnostics = getattr(_local, "diagnostics", None)
    if diagnostics is not None:
        diagnostics.increment("symbol_binds")
    try:
        if window_source is not None:
            return compiled.decoded_plan.bind_source(window_source)
        return compiled.bind_layout(bindings)
    except pyreloc.BindError as error:
        raise UnsupportedRecipe("bind_error", str(error)) from error


@contextmanager
def _validated_binding(compiled, src, bindings, destination=None):
    previous = getattr(_local, "validated_binding", None)
    import torch

    _local.validated_binding = (compiled, src, compat.storage_snapshot(src), dict(bindings),
                               destination, (src.requires_grad, torch.is_grad_enabled()))
    try:
        yield
    finally:
        _local.validated_binding = previous


def _validated_preparation(compiled, src):
    """Reuse only admission/binding from this exact live frontend invocation.

    The storage/metadata snapshot and gradient state are read again. A direct
    caller or a changed source takes the full admission path. Nothing survives
    the surrounding thread-local scope, and returned bindings are fresh.
    """
    import torch

    checked = getattr(_local, "validated_binding", None)
    if (checked is not None and checked[0] is compiled and checked[1] is src
            and checked[4] is not None
            and checked[5] == (src.requires_grad, torch.is_grad_enabled())
            and checked[2] == compat.storage_snapshot(src)):
        return dict(checked[3]), checked[4]
    return None


def _prepared_destination(compiled, bindings, device, shared):
    if shared is None:
        return destination_descriptor(compiled, bindings, device)
    descriptor = shared[1]
    if descriptor.device == device:
        return descriptor
    return ConcreteDescriptor(descriptor.shape, descriptor.strides, descriptor.dtype, device)


@contextmanager
def _counting_binds(diagnostics):
    previous = getattr(_local, "diagnostics", None)
    _local.diagnostics = diagnostics
    try:
        yield
    finally:
        _local.diagnostics = previous


def destination_descriptor(compiled, bindings, device):
    import torch

    def evaluate(value):
        try:
            return expression(value).evaluate(bindings, checked=True)
        except KeyError as error:
            raise UnsupportedRecipe("missing_symbol", str(error)) from error
        except GuardError as error:
            raise UnsupportedRecipe(error.reason, str(error)) from error

    if hasattr(compiled, "_destination_metadata"):
        try:
            shape, strides, dtype = compiled._destination_metadata(tuple(sorted(bindings.items())))
        except KeyError as error:
            raise UnsupportedRecipe("missing_symbol", str(error)) from error
        except GuardError as error:
            raise UnsupportedRecipe(error.reason, str(error)) from error
        return ConcreteDescriptor(shape, strides, dtype, torch.device(device))
    logical = compiled.logical_destination
    shape = tuple(evaluate(dim) for dim in logical.shape)
    strides = tuple(evaluate(dim) for dim in logical.strides)
    if evaluate(logical.offset) != 0 or any(dim <= 0 for dim in shape):
        raise UnsupportedRecipe("destination_descriptor", "expected dense positive zero-offset output")
    return ConcreteDescriptor(shape, strides, logical.dtype, torch.device(device))


_dtype_name = compat.dtype_name


def verify_result(result, src, destination):
    """Enforce the functional promise on any result handed back to a caller.

    The result must be a fresh tensor (never aliasing the source) with the
    destination's shape, dtype, zero offset and device. Strides are compared
    only on extents larger than one: a size-one axis addresses no elements, so
    PyTorch's own fallback may legitimately report a different stride there.
    """
    import torch

    if not isinstance(result, torch.Tensor):
        raise RuntimeError("reloc_torch produced a non-tensor result")
    if compat.tensors_alias(result, src):
        raise RuntimeError("reloc_torch result must not alias its input")
    actual = (tuple(result.shape), tuple(result.stride()), _dtype_name(result.dtype), result.storage_offset())
    expected = (tuple(destination.shape), tuple(destination.strides), destination.dtype, 0)
    if actual[0] != expected[0] or actual[2] != expected[2] or actual[3] != 0:
        raise RuntimeError(f"reloc_torch output metadata mismatch: got {actual}, expected {expected}")
    for size, stride, promised in zip(actual[0], actual[1], expected[1]):
        if size != 1 and stride != promised:
            raise RuntimeError(f"reloc_torch output metadata mismatch: got {actual}, expected {expected}")
    device = destination.device
    if result.device.type != device.type or (
        device.index is not None and result.device.index != device.index
    ):
        raise RuntimeError(f"reloc_torch output device {result.device} does not match declared {device}")
    return result


def prepare_host_call(compiled, src, device, *, non_blocking=False):
    """Frontend preflight: metadata guards, exact binding, standalone bind, destination.

    Allocates nothing and launches nothing. Adapters add their own storage,
    device and capability checks around it.
    """
    import torch

    if non_blocking:
        raise UnsupportedRecipe("nonblocking_unavailable", "blocking transfers only")
    device = torch.device(device)
    reason = source_reason(src)
    if reason is not None:
        raise UnsupportedRecipe(reason, f"source tensor rejected: {reason}")
    bindings = bind_symbols(compiled, src)
    bound = bind_plan(compiled, bindings)
    destination = destination_descriptor(compiled, bindings, device)
    return PreparedCall(compiled, src, bindings, bound, destination, non_blocking)


class TransportAdapter:
    """Production bridge to R2's ``reloc_torch.transport`` (issue #146).

    R2 owns storage validation, allocation, stream ordering and completion.
    While that module is absent every preflight is the expected exclusion
    ``runtime_unavailable``: the original region runs and nothing launches.

    ``transfer_resources=AUTO`` lazily owns layout and typed resources; an explicit
    TransferResources is borrowed. None (the default) keeps per-call resources.
    Entry lifetimes never control this owner's lifetime; call close() to drain
    an owned cache. Typed scratch has its own explicit limits and one exclusive
    context; typed placement still uses the separate dispatch policy.
    """

    execution_kind = "native"
    REQUEST_ATTRIBUTES = ("bindings", "destination")

    MODULE = f"{__package__}.transport"

    def __init__(self, *, transfer_resources=None, transfer_options=None, placement=None, prepared_execution=False,
                 indexed_h2d=None):
        from .automatic import AutomaticPreparedExecution, normalize_policy
        policy = normalize_policy(prepared_execution)
        self._prepared = AutomaticPreparedExecution(policy) if policy is not None else None
        self._transfer_options = _transfer_configuration(transfer_resources, transfer_options, indexed_h2d=indexed_h2d)
        self._indexed_h2d = indexed_h2d
        self._indexed_options = indexed_h2d._overrides() if indexed_h2d is not None else {}
        self._indexed_transfer_options = self._transfer_options | self._indexed_options
        self._owns_resources = transfer_resources is AUTO
        self.placement = placement
        # Stable through AUTO materialization, unique even after an adapter dies.
        self._placement_owner = object()
        self._resources = None if self._owns_resources else transfer_resources
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._closed = False
        self._module = None
        self.unavailable_reason = None
        try:
            module = importlib.import_module(self.MODULE)
        except ModuleNotFoundError as error:
            # Only the bridge module itself may be absent; a present module
            # that fails to import its own dependencies is a real error.
            if error.name != self.MODULE:
                raise
            self.unavailable_reason = (
                f"{self.MODULE} is not available ({error}); "
                "R2 (#146) has not been delivered"
            )
        else:
            self._module = module

    def _check_process(self):
        # Inherited Python locks are unsafe too, even before AUTO materializes.
        if os.getpid() != self._pid:
            raise RuntimeError("process_mismatch: transport adapter belongs to another process")

    def _require_open(self):
        self._check_process()
        if self._closed:
            raise RuntimeError("resources_closed: TransportAdapter is closed")

    def resource_stats(self):
        """Native counters, or None while disabled/unmaterialized; never allocate."""
        self._check_process()
        with self._lock:
            resources = self._resources
        return None if resources is None else resources.stats()

    def close(self):
        self._check_process()
        with self._lock:
            self._closed = True
            resources = self._resources if self._owns_resources else None
        # Native close can wait with the GIL released. No Python owner lock is
        # held, so in-flight work and stats can make progress while it drains.
        try:
            if self._prepared is not None:
                self._prepared.close()
        finally:
            if resources is not None:
                resources.close()

    def _prepared_resources(self):
        with self._lock:
            self._require_open()
            if self._owns_resources and self._resources is None:
                self._resources = TransferResources()
            return self._resources

    def prepared_stats(self):
        return None if self._prepared is None else self._prepared.stats()

    @property
    def available(self):
        return self._module is not None

    @property
    def capability_identity(self):
        if not self.available:
            return "reloc_torch.transport/unavailable"
        return f"reloc_torch.transport/{getattr(self._module, 'CAPABILITY_IDENTITY', '0')}"

    def d2h_resource_state(self):
        """Blocking D2H uses ephemeral buffers and never leases retained capacity."""
        resources = self._resources
        if resources is None:
            return (0, not self._closed)
        return (resources.native.stats()["generation"], not self._closed and not resources.closed)

    def placement_configuration(self):
        """Scalar settings plus owner generation; pinning remains a separate knob."""
        self._require_open()
        with self._lock:
            resources = self._resources
        retained = self._owns_resources or resources is not None
        limits = (dict(resources._configuration) if resources is not None else
                  dict(TransferResources.__init__.__kwdefaults__) if retained else None)
        options = dict(self._transfer_options)
        pool = options.pop('gather_pool', None)
        if pool is not None:
            options['gather_pool_threads'] = pool.threads
        generation = resources.native.stats()['generation'] if resources is not None else 0
        return dict(options=options, resource_limits=limits, retained=retained,
                    completion='blocking'), (self._placement_owner, generation), retained

    def placement_capacity(self, typed):
        """Invalidate observed reuse after growth, replacement or eviction."""
        with self._lock:
            resources = self._resources
        if resources is None:
            return None
        if typed:
            stats = resources.native_typed.stats()
            return tuple(stats[k] for k in ('context_creations', 'evictions', 'device_allocations',
                                             'host_allocations', 'frees', 'retained_bytes'))
        stats = resources.native.stats()
        return tuple(stats[k] for k in ('growths', 'evictions', 'staging_allocations',
                                         'staging_frees', 'retained_allocated_bytes'))

    def preflight(self, compiled, src, device, *, non_blocking=False, parameters=None, index=None, implementation=""):
        self._require_open()
        import torch

        if not self.available:
            raise UnsupportedRecipe("runtime_unavailable", self.unavailable_reason)
        if self._prepared is not None:
            request = self._prepared.prepare(self, compiled, src, device, non_blocking=non_blocking,
                parameters=parameters, index=index, implementation=implementation)
            if request is not None:
                return PreparedCall(compiled, src, dict(request.bindings), None,
                                    request.destination, non_blocking, request=request)
        if getattr(compiled, "typed", False) or index is not None:
            # C4: typed recipes run through R3's dispatch bridge; parameters
            # are CPU tensors bound by declared name and snapshotted there.
            pool = self._transfer_options.get("gather_pool")
            threads = (pool.threads if pool is not None else
                       self._transfer_options.get("gather_threads", 8))
            if threads == 0:
                threads = os.cpu_count() or 1
            if index is not None:
                from .index_select import prepare_index_select_transfer
                request = prepare_index_select_transfer(compiled, src, index, device, threads=threads)
            else:
                request = self._dispatch().prepare_typed_transfer(
                    compiled, src, device, parameters=dict(parameters or {}), threads=threads,
                    implementation=implementation,
                )
        else:
            request = self._module.prepare_transfer(compiled, src, device, non_blocking=non_blocking)
        missing = [name for name in self.REQUEST_ATTRIBUTES if not hasattr(request, name)]
        if missing:
            raise RuntimeError(
                "R2 prepare_transfer result lacks the documented attributes "
                f"{missing}; reconcile TransportAdapter with reloc_torch.transport"
            )
        destination = request.destination
        if not isinstance(destination, ConcreteDescriptor):
            destination = ConcreteDescriptor(
                tuple(destination.shape), tuple(destination.strides),
                compat.dtype_name(destination.dtype), torch.device(destination.device),
            )
        return PreparedCall(
            compiled, src, dict(request.bindings), getattr(request, "bound", None),
            destination, non_blocking, request=request,
        )

    def execute(self, call):
        self._check_process()
        if self._prepared is not None:
            from .automatic import _Invocation
            if isinstance(call.request, _Invocation):
                self._require_open()
                call.recheck()
                return self._prepared.execute(call.request, indexed_options=self._indexed_options)
        indexed = getattr(call.request, "index", None) is not None
        typed = getattr(call.compiled, "typed", False) or indexed
        with self._lock:
            self._require_open()
            if self._owns_resources and self._resources is None:
                self._resources = TransferResources()
            resources = self._resources
        if typed:
            options = self._indexed_transfer_options if indexed else self._transfer_options
            result = self._dispatch().execute_typed_transfer(call.request, resources=resources, **options)
            call.report = result.report
            call.staging = getattr(call.request, "staging", ())
            return result.tensor
        result = self._module.execute_transfer(call.request, resources=resources, **self._transfer_options)
        call.staging = getattr(call.request, "staging", ())
        return result

    def _dispatch(self):
        return importlib.import_module(f"{__package__}.dispatch")


def _derived_symbols(entry, src):
    values = []
    for name in entry.compiled.symbols:
        source = next((s for s in entry.compiled.symbol_sources if s.name == name), None)
        if source is None or source.operand == 'size' or source.axis >= src.dim():
            return None
        values.append(int(src.shape[source.axis]))
    return values


def _fallback(entry, src, symbols, reason, promised=None, parameters=()):
    if entry.forced_plan is not None:
        raise UnsupportedRecipe(reason, entry.forced_plan)
    if symbols is None:
        # Symbol values only matter for the original region's scalar
        # placeholders; eager identity entries have none.
        symbols = ()
        if entry.symbolic_bindings:
            symbols = _derived_symbols(entry, src)
            if symbols is None:
                raise RuntimeError(
                    "cannot evaluate the original region's scalar placeholders for a "
                    f"source of rank {src.dim()} (recipe symbols {entry.compiled.symbols})"
                )
    entry.diagnostics.record_fallback(reason, getattr(entry, "d2h_decision_id", None))
    result = entry.fallback(src, *symbols, parameters=tuple(parameters))
    return result if promised is None else verify_result(result, src, promised)


def execute_or_fallback(entry, src, symbols, device, *, non_blocking=False, declared=None, parameters=()):
    """Preflight, then either dispatch once or run the original region once.

    ``symbols`` is the ordered list of concrete values supplied by the op (or
    ``None`` when the caller supplies none); the frontend guards bind the exact
    name-to-value map from real source metadata first and reconcile it with the
    supplied symbols, so every expected exclusion has a stable reason before the
    adapter is consulted. ``declared`` optionally carries the output metadata
    promised to the graph; a mismatch with the compiled descriptor is an error,
    never a fallback. ``parameters`` are the typed region's runtime parameter
    tensors in recipe declaration order (C4); they reach the adapter by
    declared name and the original region positionally. Every result handed
    back, from the adapter or from the original region once the promised
    metadata is known, passes ``verify_result``.
    """
    import torch

    if entry.closed:
        raise RuntimeError("execution entry is closed")
    device = torch.device(device)
    parameters = tuple(parameters)
    typed = getattr(entry.compiled, "typed", False)
    names = ('index',) if entry.indexed else (tuple(p.name for p in entry.compiled.parameters) if typed else ())
    if len(parameters) != len(names):
        raise RuntimeError(
            f"expected {len(names)} runtime parameters {names} for {entry.describe()}, got {len(parameters)}"
        )
    with suspend_interception():
        if non_blocking:
            return _fallback(entry, src, symbols, "nonblocking_unavailable", declared, parameters)
        reason = source_reason(src)
        if reason is not None:
            return _fallback(entry, src, symbols, reason, declared, parameters)
        try:
            if entry.indexed:
                from .index_select import bind_index_select
                bindings = bind_index_select(entry.compiled, src, parameters[0])
            elif entry.compiled.recipe.size_inputs:
                if symbols is None or len(symbols) != len(entry.compiled.symbols):
                    raise RuntimeError("symbolic padding requires all size inputs")
                supplied = dict(zip(entry.compiled.symbols, symbols))
                sizes = tuple(int(supplied[name]) for name in entry.compiled.recipe.size_inputs)
                bindings = entry.compiled.bind_values(src, sizes=sizes)
            else:
                bindings = bind_symbols(entry.compiled, src)
            destination = destination_descriptor(entry.compiled, bindings, device)
            for guard in entry.extent_guards:
                if expression(guard).evaluate(bindings, checked=True) < 2:
                    raise UnsupportedRecipe("singleton_extent", f"{guard} binds below two")
        except UnsupportedRecipe as error:
            return _fallback(entry, src, symbols, error.reason, declared, parameters)
        except (KeyError, GuardError) as error:
            return _fallback(entry, src, symbols, getattr(error, "reason", "missing_symbol"), declared, parameters)
        promised = destination if declared is None else declared
        if symbols is not None:
            expected = [bindings[name] for name in entry.compiled.symbols]
            if [int(value) for value in symbols] != expected:
                return _fallback(entry, src, symbols, "symbol_mismatch", promised, parameters)
        if declared is not None and (
            tuple(declared.shape) != destination.shape or tuple(declared.strides) != destination.strides
        ):
            raise RuntimeError(
                f"declared output metadata {tuple(declared.shape)}/{tuple(declared.strides)} "
                f"does not match the compiled {entry.direction} descriptor "
                f"{destination.shape}/{destination.strides}"
            )
        options = {"non_blocking": non_blocking}
        if entry.row_upload:
            from .row_scale import guard
            reason = guard(entry.row_upload, src, parameters[0], device)
            if reason:
                return _fallback(entry, src, symbols, reason, promised, parameters)
            if entry.row_upload == "nonblocking":
                try:
                    result = entry.row_uploads.submit(entry.compiled, src, parameters[0],
                                                      bindings, destination)
                except UnsupportedRecipe as error:
                    return _fallback(entry, src, symbols, error.reason, promised, parameters)
                return verify_result(result, src, promised)
            if entry.row_upload == "blocking":
                options["implementation"] = "cpu_stages_cuda_stages@0"
        placement = getattr(entry.runtime, 'placement', None)
        decision = placement.choose(entry.compiled, src, device, entry.runtime) if placement is not None else None
        if decision is not None:
            from .placement import gpu_implementation, replay
            path = decision[0]
            if path in ('native', 'torch_cpu', 'torch_gpu'):
                # Selection is complete. Any launch failure is terminal; never
                # retry another implementation after work may have started.
                try:
                    if path == 'native':
                        result = entry.original(src, *entry.scalar_arguments(symbols or ()), *parameters)
                        cuda_device = device if entry.direction == 'h2d' else src.device
                        torch.cuda.current_stream(cuda_device).synchronize()
                    else:
                        result = replay(entry.compiled.recipe, src, device, path)
                    result = verify_result(result, src, promised)
                except Exception as error:
                    raise ExecutionError(f"placement {path} execution failed for {entry.describe()}: {error}",
                                         direction=entry.direction, handle=entry.handle) from error
                placement.succeeded(decision, entry.runtime)
                entry.diagnostics.record_execution("torch", fx_region=entry.fx_region)
                return result
            if typed:
                options['implementation'] = decision[2].get('implementation_id') or (
                    'cpu_reference' if path == 'sym_cpu' else gpu_implementation(entry.compiled.recipe))
        if entry.indexed:
            if not isinstance(entry.runtime, TransportAdapter):
                return _fallback(entry, src, symbols, 'indexed_runtime_unavailable', promised, parameters)
            options['index'] = parameters[0]
        elif typed:
            options["parameters"] = dict(zip(names, parameters))
        try:
            with _counting_binds(entry.diagnostics), _validated_binding(entry.compiled, src, bindings, destination):
                call = entry.runtime.preflight(entry.compiled, src, device, **options)
        except UnsupportedRecipe as error:
            if decision is not None:
                # Do not label a forced/calibrated Sym row as a native run.
                # Capability failures precede launch and remain explicit.
                raise UnsupportedRecipe('placement_unavailable',
                                        f'{decision[0]}: {error}') from error
            return _fallback(entry, src, symbols, error.reason, promised, parameters)
        if call.bindings != bindings or tuple(call.destination.shape) != destination.shape:
            raise RuntimeError("runtime adapter disagreed with the frontend binding")
        call.recheck()
        call.consume()
        entry.diagnostics.increment("runtime_executions")
        try:
            result = entry.runtime.execute(call)
        except Exception as error:
            raise ExecutionError(
                f"reloc_torch {entry.direction} execution failed for "
                f"{entry.describe()}: {error}",
                direction=entry.direction,
                handle=entry.handle,
            ) from error
        if getattr(call, "report", None) is not None:
            entry.diagnostics.record_dispatch(call.report)
        if entry.indexed:
            # Prepared executions already contribute to the owner's typed totals.
            report = call.report if call.report is not None else call.request.indexed_report
            entry.diagnostics.record_indexed_h2d(entry.runtime._indexed_h2d, report)
        entry.diagnostics.record_staging(getattr(call, "staging", ()))
        result = verify_result(result, src, promised)
        if decision is not None:
            placement.succeeded(decision, entry.runtime)
        kind = getattr(entry.runtime, "execution_kind", "custom")
        entry.diagnostics.record_execution(kind, fx_region=entry.fx_region)
        return result


__all__ = (
    "ConcreteDescriptor",
    "ExecutionEntry",
    "ExecutionError",
    "PreparedCall",
    "RuntimeAdapter",
    "TransportAdapter",
    "bind_plan",
    "bind_symbols",
    "destination_descriptor",
    "execute_or_fallback",
    "interception_suspended",
    "load_plan",
    "prepare_host_call",
    "source_reason",
    "suspend_interception",
    "verify_result",
)
