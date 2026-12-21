"""Admission and native host execution for static wire-v3 window regions."""
from dataclasses import dataclass
import hashlib
import json

from .artifact import _exact_keys, _integer, _validate_base


@dataclass(frozen=True)
class WindowArtifact:
    plan: bytes
    _metadata: str
    _program: object

    @property
    def manifest(self):
        return json.loads(self._metadata)

    @property
    def cache_key(self):
        # The manifest includes the compiler, source digest and full wire
        # digest (including result order, source slots and displacements).
        return hashlib.sha256(self._metadata.encode()).hexdigest()

    def execute(self, inputs, outputs):
        """Execute synchronously into disjoint dense host buffers in return order."""
        self._program.execute(inputs, outputs)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def admit_windows(mlir, plan, manifest):
    """Check both digests and cross-check metadata against the native decoder."""
    import pyreloc

    _exact_keys(manifest, ("schema_version", "wire_version", "compiler", "status",
                           "plan_count", "inputs", "results", "input_sha256", "plan_sha256"),
                "window manifest")
    _validate_base(manifest, (4, 3))
    if (manifest["status"] != "ok" or
            manifest["input_sha256"] != hashlib.sha256(mlir).hexdigest() or
            manifest["plan_sha256"] != hashlib.sha256(plan).hexdigest()):
        raise RuntimeError("window artifact digest or status mismatch")
    program = pyreloc.load_window_program(plan)
    # Strict JSON comparison distinguishes true/false from 1/0.
    if (_integer(manifest["plan_count"], "plan_count") != len(program.results) or
            _canonical(manifest["inputs"]) != _canonical(program.inputs) or
            _canonical(manifest["results"]) != _canonical(program.results)):
        raise RuntimeError("window manifest does not match decoded program")
    return WindowArtifact(plan, _canonical(manifest), program)


def _axes(shape, strides):
    """Compare static maps across rank-changing coalescing and singleton axes."""
    axes = []
    for extent, stride in zip(reversed(shape), reversed(strides), strict=True):
        if extent == 1:
            continue
        if axes and stride == axes[-1][0] * axes[-1][1]:
            axes[-1] = (axes[-1][0] * extent, axes[-1][1])
        else:
            axes.append((extent, stride))
    return axes


def admit_transfer(recipe, mlir, plan, manifest):
    """Recheck the requested logical map independently of the compiler's fold."""
    from .artifact import CompiledRecipe
    from .recipe import Reshape, Transpose, Window
    from .symbolic import expression, operation_shape

    if recipe.direction != "h2d":
        raise RuntimeError("window transfer requires a host source")
    artifact = admit_windows(mlir, plan, manifest)
    src, dst = recipe.source, recipe.destination
    shape = src.shape
    strides = tuple(expression(s).evaluate({}) for s in src.strides)
    base = 0
    for position, op in enumerate(recipe.operations):
        if isinstance(op, Window):
            shape = operation_shape(shape, op)
            base += op.start * strides[op.axis]
            strides = tuple(s * op.step if i == op.axis else s for i, s in enumerate(strides))
        elif isinstance(op, Reshape):
            # Only the singleton just selected may disappear. Other reshapes
            # require a separate proof of the source stride map.
            previous = recipe.operations[position - 1] if position else None
            if not isinstance(previous, Window) or previous.count != 1:
                raise RuntimeError("expected a singleton window before rank reduction")
            axis = previous.axis
            reduced = operation_shape(shape, op)
            if reduced != shape[:axis] + shape[axis + 1:]:
                raise RuntimeError("window rank reduction changed an unselected dimension")
            shape = reduced
            strides = strides[:axis] + strides[axis + 1:]
        elif isinstance(op, Transpose):
            shape = operation_shape(shape, op)
            strides = tuple(strides[i] for i in op.perm)
        else:
            raise RuntimeError("expected a layout-only window transfer")
    result = [expression(d).evaluate({}) for d in shape]
    source = [expression(d).evaluate({}) for d in src.shape]
    if (result != [expression(d).evaluate({}) for d in dst.shape] or
            manifest["inputs"] != [dict(shape=source, dtype=src.dtype)] or
            manifest["results"] != [dict(shape=result, dtype=dst.dtype, input=0, base=base, typed=False)] or
            _axes(result, strides) != _axes(*artifact._program.transfer_axes)):
        raise RuntimeError("compiled window map disagrees with the recipe")
    return CompiledRecipe(recipe, plan, _validate_base(manifest, (4, 3)), 3, (), (), (), src, dst, manifest)
