"""Admission for wire-v3 windows and wire-v0 packed backing transfers."""
from dataclasses import dataclass, replace
import hashlib
import json

from .artifact import _exact_keys, _integer, _validate_base
from .recipe import InterleaveRecipe, RepeatedReadRecipe, RepeatRecipe, ConcatRecipe, CopyRecipe, PlacementRecipe, Recipe, SplitRecipe, UnbindRecipe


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


def admit_windows(mlir, plan, manifest, *, schema=4):
    """Check both digests and cross-check metadata against the native decoder."""
    import pyreloc

    _exact_keys(manifest, ("schema_version", "wire_version", "compiler", "status",
                           "plan_count", "inputs", "results", "input_sha256", "plan_sha256",
                           *(("batch", "offsets") if schema in (5, 6, 7) else ()),
                           *(("axis",) if schema == 6 else ())),
                "window manifest")
    _validate_base(manifest, (schema, 3))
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


@dataclass(frozen=True)
class PlacementArtifact:
    recipe: PlacementRecipe
    window: WindowArtifact
    layouts: tuple
    offsets: tuple
    concat: object = None
    copies: object = None
    direct_stack: object = None
    compact_stack: object = None

    def with_compact_stack(self):
        import pyreloc
        from .artifact import UnsupportedRecipe

        try:
            layout = self.window._program.bind_compact_stack(self.offsets)
        except pyreloc.BindError as error:
            raise UnsupportedRecipe("compact_stack_layout", str(error)) from error
        return replace(self, compact_stack=layout)

    @property
    def compact_shape(self):
        return (self.compact_stack.pitch // self.layouts[0].element_size,)

    def with_direct_stack(self, *, padding_only=False, specialize=False):
        """Bind only after the stack plan, offsets and pad maps are admitted."""
        import pyreloc
        from .artifact import UnsupportedRecipe

        try:
            layout = self.window._program.bind_padded_stack(
                self.offsets, padding_only=padding_only, specialize=specialize)
        except pyreloc.BindError as error:
            raise UnsupportedRecipe("direct_stack_layout", str(error)) from error
        return replace(self, direct_stack=layout)


def _check_slot(slot, bound):
    # Native binding merges adjacent unpadded axes. Reconstruct the ordered
    # source and destination strides and compare every fill bit at that rank.
    pads = {op.axis: (op.lo.value, op.hi.value, op.fill.bits) for op in slot.operations
            if op.lo.value or op.hi.value}
    extents, src, dst, regions = [], [], [], []
    run = 1
    for axis, dim in enumerate(slot.source.shape):
        run *= dim.value
        if axis in pads:
            regions.append((len(extents), *pads[axis]))
        elif axis + 1 < len(slot.source.shape) and axis + 1 not in pads:
            continue
        extents.append(run)
        src.append(slot.source.strides[axis].value)
        dst.append(slot.destination.strides[axis].value)
        run = 1
    if (bound.extents != extents or bound.src_strides != src or
            bound.dst_strides != dst or bound.pad_regions != regions):
        raise RuntimeError("compiled stack map disagrees with the recipe")


@dataclass(frozen=True)
class UnbindArtifact:
    recipe: UnbindRecipe
    plan: bytes
    layout: object
    strides: tuple
    offsets: tuple
    manifest: dict


@dataclass(frozen=True)
class BroadcastArtifact:
    recipe: RepeatedReadRecipe
    plan: bytes
    layout: object
    tiles: tuple
    reads: tuple
    writes: tuple
    manifest: dict


def _check_broadcast(recipe, mapping):
    from .symbolic import Const, broadcast_shape, dense_strides

    src = tuple(d.value for d in recipe.source.shape)
    shape = recipe.shape
    padded = (1,) * (len(shape) - len(src)) + src
    strides = dense_strides(tuple(map(Const, padded)))
    expected = dict(shape=list(shape))
    if isinstance(recipe, InterleaveRecipe):
        # The new inner axis enumerates copies of the same source element.
        if recipe.axis is None:
            from math import prod
            tiles, reads, index = [prod(src)], [1], 1
        else:
            tiles, reads, index = list(src), [s.value for s in strides], recipe.axis + 1
        tiles.insert(index, recipe.count)
        reads.insert(index, 0)
        expected["tiles"] = tiles
    elif isinstance(recipe, RepeatRecipe):
        tiles, reads = [], []
        for n, stride, factor in zip(padded, strides, recipe.factors):
            # Reconstruct the quotient and remainder axes independently.
            if factor > 1:
                tiles.append(factor)
                reads.append(0)
            if n > 1 or factor == 1:
                tiles.append(n)
                reads.append(stride.value)
        expected["tiles"] = tiles
    else:
        tiles = broadcast_shape(src, shape, 4 if recipe.source.dtype == "float32" else 2)
        reads = [s.value if n == m else 0 for s, n, m in zip(strides, padded, shape)]
    expected["reads"] = reads
    expected["writes"] = [s.value for s in dense_strides(tuple(map(Const, tiles)))]
    if _canonical(mapping) != _canonical(expected):
        raise RuntimeError("broadcast map disagrees with the recipe")


def _decode_backing(recipe, mlir, plan, manifest):
    import pyreloc
    from .artifact import _admit

    broadcast = isinstance(recipe, RepeatedReadRecipe)
    schema = 10 if isinstance(recipe, (RepeatRecipe, InterleaveRecipe)) else 9 if broadcast else 8
    _validate_base(manifest, (schema, 0))
    layout = dict(manifest)
    views = layout.pop("broadcast" if broadcast else "views")
    src = recipe.source
    # Verify the compact identity plan and both digests before accepting
    # any destination-side coordinates.
    layout["schema_version"] = 1
    backing = _admit(Recipe(src, (), src, "h2d"), mlir, plan, layout)
    bound = backing.bind_layout({})
    if bound.element_size != (4 if src.dtype == "float32" else 2):
        raise RuntimeError("packed backing width mismatch")
    direct = pyreloc.PlacementLayout.bind_backing(bound, [d.value for d in src.shape])
    if broadcast:
        _check_broadcast(recipe, views)
        return BroadcastArtifact(recipe, plan, direct, tuple(views.get("tiles", views["shape"])),
                                 tuple(views["reads"]), tuple(views["writes"]), manifest)

    strides = [src.strides[d].value for d in recipe.order]
    step = strides.pop(recipe.axis)
    offsets = [i * step for i in range(recipe.count)]
    expected = dict(order=list(recipe.order), axis=recipe.axis, strides=strides, offsets=offsets)
    if _canonical(views) != _canonical(expected):
        raise RuntimeError("unbind view map disagrees with the recipe")
    return UnbindArtifact(recipe, plan, direct, tuple(views["strides"]), tuple(views["offsets"]), manifest)


@dataclass(frozen=True)
class SplitArtifact:
    recipe: SplitRecipe
    window: WindowArtifact


def _decode_split(recipe, mlir, plan, manifest):
    window = admit_windows(mlir, plan, manifest)
    src = recipe.source
    strides = [s.value for s in src.strides]
    if manifest["inputs"] != [dict(shape=[d.value for d in src.shape], dtype=src.dtype)]:
        raise RuntimeError("split input mismatch")
    starts = []
    offset = 0
    for size in recipe.sizes:
        starts.append(offset)
        offset += size * strides[recipe.axis]
    if recipe.drop_axis:
        del strides[recipe.axis]
    for index, dst, result, axes in zip(recipe.pieces, recipe.destinations,
                                         manifest["results"], window._program.transfer_maps, strict=True):
        shape = [d.value for d in dst.shape]
        expected = dict(shape=shape, dtype=src.dtype, input=0, base=starts[index], typed=False)
        if result != expected or _axes(shape, strides) != _axes(*axes):
            raise RuntimeError("compiled split map disagrees with the recipe")
    return SplitArtifact(recipe, window)


def admit_placement(recipe, mlir, plan, manifest):
    import pyreloc
    from .artifact import UnsupportedRecipe

    try:
        if isinstance(recipe, (RepeatedReadRecipe, UnbindRecipe)):
            return _decode_backing(recipe, mlir, plan, manifest)
        if isinstance(recipe, SplitRecipe):
            return _decode_split(recipe, mlir, plan, manifest)
        return _decode_placement(recipe, mlir, plan, manifest)
    except (RuntimeError, ValueError, TypeError, KeyError,
            pyreloc.BindError, pyreloc.DecodeError) as error:
        raise UnsupportedRecipe("invalid_artifact", str(error)) from error


def _decode_placement(recipe, mlir, plan, manifest):
    concat = isinstance(recipe, ConcatRecipe)
    copies = isinstance(recipe, CopyRecipe)
    window = admit_windows(mlir, plan, manifest, schema=7 if copies else 6 if concat else 5)

    def describe(spec):
        return dict(shape=[d.value for d in spec.shape], dtype=spec.dtype)

    expected = [dict(**describe(slot.destination), input=i, typed=False, base=0)
                for i, slot in enumerate(recipe.slots)]
    if (_canonical(manifest["batch"]) != _canonical(describe(recipe.destination)) or
            manifest["inputs"] != [describe(slot.source) for slot in recipe.slots] or
            manifest["results"] != expected):
        raise RuntimeError("compiled placement descriptors disagree with the recipe")
    offsets = tuple(_integer(n, "offset") for n in manifest["offsets"])
    if copies:
        dst = recipe.destination
        height, width = (dim.value for dim in dst.shape[-2:])
        size = {"float32": 4, "float16": 2}[dst.dtype]
        expected_offsets = tuple(((p * height + y) * width + x) * size
                                 for p, y, x in recipe.origins)
        if offsets != expected_offsets or recipe.slots[0].source != dst:
            raise RuntimeError("copy offsets or initial destination disagree with the recipe")
        layout = window._program.bind_copies(offsets)
        return PlacementArtifact(recipe, window, (), offsets, copies=layout)
    if concat:
        if _integer(manifest["axis"], "axis") != recipe.axis:
            raise RuntimeError("concat axis disagrees with the recipe")
        layout = window._program.bind_concat(recipe.axis, offsets)
        return PlacementArtifact(recipe, window, (), offsets, layout)
    layouts = tuple(window._program.stack_layouts(offsets))
    for slot, bound in zip(recipe.slots, layouts, strict=True):
        _check_slot(slot, bound)
    return PlacementArtifact(recipe, window, layouts, offsets)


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
