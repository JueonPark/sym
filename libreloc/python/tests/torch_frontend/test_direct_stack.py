"""Opt-in compact H2D into a zeroed final batch."""
import pytest
import torch
from torch.nn.functional import pad

import pyreloc
from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.transport import _storage_view


def pair(a, b):
    return torch.stack([pad(a.to("cuda:0"), (0, 3, 0, 0)),
                        pad(b.to("cuda:0"), (0, 0, 0, 2))])


def reverse(a, b):
    return torch.stack([pad(b.to("cuda:0"), (0, 0, 0, 2)),
                        pad(a.to("cuda:0"), (0, 3, 0, 0))])


def equal(a, b):
    return torch.stack([a.to("cuda:0"), b.to("cuda:0")])


def corners(a, b):
    return torch.stack([pad(a.to("cuda:0"), (0, 3, 0, 2)), b.to("cuda:0")])


def images(fn):
    shapes = ((5, 4), (3, 7))
    if fn is corners:
        shapes = ((3, 4), (5, 7))
    elif fn is equal:
        shapes = ((5, 7), (5, 7))
    a, b = [torch.arange(3*h*w, dtype=torch.float32).reshape(3, h, w) for h, w in shapes]
    a[0, 0, 0] = -0.
    return a, b + 1000


def recipe(fn, args):
    candidate, = import_graph(torch.fx.symbolic_trace(fn), args).candidates
    return candidate.recipe


def host(tensor):
    return _storage_view(tensor, "host", -1)


MODES = ("direct", "direct_padding", "direct_geometry", "direct_geometry_padding")


def expected_plan(fn, mode):
    pad = mode.endswith("_padding")
    shapes = {pair: ["2d", "2d"], reverse: ["2d", "2d"],
              corners: ["3d", "contiguous"], equal: ["contiguous"]*2}
    copies = shapes[fn] if "geometry" in mode else ["per_plane"]*2
    fills = {pair: ["2d", "2d"], reverse: ["2d", "2d"],
             corners: ["3d", "2d"], equal: []}
    return dict(copy_modes=copies, copy_calls=2 if "geometry" in mode else 6,
                fill_modes=fills[fn] if pad else ["contiguous"],
                zero_bytes=840 - sum(t.nbytes for t in images(fn)) if pad else 840)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fn", [pair, reverse, corners, equal])
def test_native_rectangles_and_zero_fill(compiler, fn, mode):
    args = images(fn)
    artifact = compiler.compile(recipe(fn, args))
    assert artifact.direct_stack is None
    program = artifact.window._program
    layout = program.bind_padded_stack(artifact.offsets, padding_only=mode.endswith("_padding"),
                                       specialize="geometry" in mode)
    assert layout.stack_plan == expected_plan(fn, mode)
    assert (layout.rows, layout.pitch, layout.offsets) == (5, 28, [0, 420])
    ordered = args[::-1] if fn is reverse else args
    out = torch.full((2, 3, 5, 7), float("nan"))
    expected = torch.zeros_like(out)
    for slot, src in zip(expected, ordered):
        slot[:, :src.size(1), :src.size(2)] = src
    layout.execute(list(map(host, ordered)), host(out), 0, (*ordered, out))
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
    for offsets in ([0, 0], [0, 416], [420, 0]):
        with pytest.raises(pyreloc.BindError):
            program.bind_padded_stack(offsets)


def test_preflight_all_sources_before_zero(compiler):
    a, b = images(pair)
    artifact = compiler.compile(recipe(pair, (a, b)))
    layout = artifact.window._program.bind_padded_stack(artifact.offsets)
    out = torch.full((2, 3, 5, 7), 42.)
    short = pyreloc.BufferView(base=b.data_ptr(), capacity_bytes=b.nbytes-4, offset_bytes=0,
                               extents=b.shape, strides=b.stride(), element_size=4, kind="host", device=-1)
    for invalid in (short, host(b.transpose(1, 2)), host(out.flatten()[:b.numel()].view_as(b))):
        with pytest.raises(pyreloc.BindError):
            layout.execute([host(a), invalid], host(out), 0, (a, b, out))
        assert (out == 42).all()


@pytest.mark.parametrize("height, mode", [(32767, "2d"), (32768, "3d")])
def test_plane_pitch_boundary_without_allocating_images(compiler, height, mode):
    from reloc_torch.recipe import Fill, Pad, Recipe, StackRecipe, TensorSpec
    from reloc_torch.symbolic import Const, dense_strides

    def spec(*dims):
        shape = tuple(map(Const, dims))
        return TensorSpec(shape, dense_strides(shape), Const(0), "float32")

    # A 2 GiB plane cannot be represented by the device pitch attribute.
    # A 3D descriptor can use the original 64 KiB row pitch instead.
    source, slot = spec(3, height - 1, 16384), spec(3, height, 16384)
    pad_bottom = Pad(1, Const(0), Const(1), Fill("float32", 0))
    slots = (Recipe(source, (pad_bottom,), slot, "h2d"), Recipe(slot, (), slot, "h2d"))
    artifact = compiler.compile(StackRecipe(slots, spec(2, 3, height, 16384)))
    plan = artifact.with_direct_stack(padding_only=True, specialize=True).direct_stack.stack_plan
    assert plan == dict(copy_modes=[mode, "contiguous"], copy_calls=2, fill_modes=[mode],
                        zero_bytes=3*65536)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("channels", [1, 3])
def test_two_corners_and_trailing_storage(compiler, device, channels):
    if device != "cpu" and not (pyreloc.cuda_enabled and torch.cuda.is_available()):
        pytest.skip("CUDA placement is unavailable")
    # Neither slot reaches the right or bottom edge. A one-row input also
    # exercises the contiguous specialization of an otherwise pitched copy.
    def padded(a, b):
        return torch.stack([pad(a.to("cuda:0"), (0, 5, 0, 4)),
                            pad(b.to("cuda:0"), (0, 4, 0, 3))])

    a = torch.full((channels, 1, 2), 2.)
    b = torch.full((channels, 2, 3), 3.)
    artifact = compiler.compile(recipe(padded, (a, b)))
    layout = artifact.window._program.bind_padded_stack(
        artifact.offsets, padding_only=True, specialize=True)
    storage = torch.full((2*channels*5*7 + 128,), 42., device=device)
    out = storage[:-128].view(2, channels, 5, 7)
    expected = torch.zeros_like(out)
    expected[0, :, :1, :2] = a
    expected[1, :, :2, :3] = b
    # Every padding byte starts dirty. Correct output and the exact
    # complement byte count leave no bytes for duplicate or live fills.
    assert layout.stack_plan["zero_bytes"] == out.nbytes - a.nbytes - b.nbytes
    view = host(out) if device == "cpu" else _storage_view(out, "cuda", 0)
    stream = 0 if device == "cpu" else torch.cuda.current_stream(0).cuda_stream
    layout.execute([host(a), host(b)], view, stream, (a, b, out))
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
    assert (storage[-128:] == 42).all()


def test_direct_stack_is_opt_in_and_fails_closed(compiler):
    with pytest.raises(ValueError, match="stack_h2d"):
        RelocBackend(stack_h2d="unknown")
    backend = RelocBackend(compiler=compiler, stack_h2d="direct")
    a, b = images(equal)
    narrow = a[:, :, :-1].contiguous()
    try:
        assert backend.compile_recipe(recipe(pair, images(pair))).direct_stack is not None
        for fn, args in [
            (equal, (a.half(), b.half())),
            (equal, (a[0], b[0])),
            (lambda x, y, z: torch.stack([t.to("cuda:0") for t in (x, y, z)]), (a, b, b.clone())),
            (lambda x, y: torch.stack([pad(x.to("cuda:0"), (1, 0)), y.to("cuda:0")]), (narrow, b)),
            (lambda x, y: torch.stack([pad(x.to("cuda:0"), (0, 1), value=1.), y.to("cuda:0")]), (narrow, b)),
            (lambda x, y: torch.stack([pad(x.to("cuda:0"), (0, 1), value=-0.), y.to("cuda:0")]), (narrow, b)),
            (lambda x, y: torch.stack([pad(x.to("cuda:0"), (0, 0, 0, 0, 0, 1)), y.to("cuda:0")]), (a[:2], b)),
        ]:
            with pytest.raises(UnsupportedRecipe, match="direct_stack_layout"):
                backend.compile_recipe(recipe(fn, args))
    finally:
        backend.close()


@pytest.mark.gpu
def test_unsupported_stack_keeps_original_graph(cuda_device):
    args = tuple(x.half() for x in images(pair))
    backend = RelocBackend(stack_h2d="direct")
    try:
        gm = torch.fx.symbolic_trace(pair)
        run = backend(gm, args)
        assert run.rewritten is gm
        torch.testing.assert_close(run(*args), pair(*args))
        assert backend.stats()["fold_failures"] == {"direct_stack_layout": 1}
        assert backend.stats()["runtime_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fn", [pair, reverse, corners, equal])
@pytest.mark.parametrize("pinned", [False, True])
def test_direct_fullgraph_caller_stream_and_fresh_output(cuda_device, fn, pinned, mode):
    backend = RelocBackend(compute_backend="inductor", stack_h2d=mode)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(fn)
            if pinned:
                a, b = a.pin_memory(), b.pin_memory()
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            first = run(a, b)
            expected = fn(a, b)
            a.add_(4)
            b.sub_(3)
            second = run(a, b)
            assert torch.cuda.current_stream().query()
            assert first.data_ptr() != second.data_ptr()
            for actual, ref in ((first, expected), (second, fn(a, b))):
                assert actual.stride() == ref.stride() and actual.device == ref.device
                assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
        stats = backend.stats()
        assert stats["direct_stack_payload_bytes"] == 2*(a.nbytes + b.nbytes)
        assert stats["direct_stack_last"] == expected_plan(fn, mode)
        assert stats["direct_stack_zero_bytes"] == 2*expected_plan(fn, mode)["zero_bytes"]
        assert stats["folded_executions"] == 2 and not stats["fallbacks"]
        assert not stats["staging_decisions"] and not stats["transfer_resources"]
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("mode", MODES)
def test_invalid_second_source_and_no_retry_after_dispatch(cuda_device, monkeypatch, mode):
    backend = RelocBackend(stack_h2d=mode)
    a, b = images(pair)
    try:
        run = backend(torch.fx.symbolic_trace(pair), (a, b))
        bad = b.transpose(1, 2).contiguous().transpose(1, 2)
        torch.testing.assert_close(run(a, bad), pair(a, bad))
        assert backend.stats()["runtime_executions"] == 0
        assert backend.stats()["fallbacks"] == {"unsupported_layout": 1}
        execute = pyreloc.PlacementLayout.execute

        def failed(*args):
            execute(*args)
            raise RuntimeError("late placement failure")

        monkeypatch.setattr(pyreloc.PlacementLayout, "execute", failed)
        with pytest.raises(RuntimeError, match="late placement failure"):
            run(a, b)
        assert backend.stats()["fallbacks"] == {"unsupported_layout": 1}
        assert backend.stats()["runtime_executions"] == 1
    finally:
        backend.close()


# The stable IDs also identify the corresponding controls in bench/issue430.
KEEP, SEPARATE, STACK, *DIRECT = (
    "detr.v1/keep_fx", "detr.v1/separate_transfers", "detr.v1/stack_transfer",
    "detr.v1/direct_stack", "detr.v1/direct_padding", "detr.v1/direct_geometry",
    "detr.v1/direct_geometry_padding",
)
COMPACT = "detr.v1/compact_inductor"
FUSED = "detr.v1/compact_triton"
PLANS = (KEEP, SEPARATE, STACK, *DIRECT, COMPACT, FUSED)


@pytest.mark.parametrize("fn", [pair, reverse, equal])
def test_stack_plans_before_rewrite(compiler, fn):
    args = images(fn)
    gm = torch.fx.symbolic_trace(fn)
    original = str(gm.graph)
    backend = RelocBackend(compiler=compiler, compute_backend="inductor")
    try:
        plans = backend.stack_plans(gm, args)
        assert tuple(p.plan_id for p in plans) == PLANS
        keep, separate, combined, *direct, upload, fused = plans
        assert keep.retained_fx == tuple(n.name for n in gm.graph.nodes if n.op == "call_function"
                                         or n.op == "call_method")
        assert separate.retained_fx == ("stack",)
        assert upload.retained_fx == tuple(n.name for n in gm.graph.nodes
                                           if n.target in (pad, torch.stack))
        assert all(not p.retained_fx for p in (combined, *direct))
        order = args[::-1] if fn is reverse else args
        compact = tuple(t.nbytes for t in order)
        for p in plans:
            assert p.rejection is None
            assert p.sources == (("b", "a") if fn is reverse else ("a", "b"))
            assert p.output_bytes == 840
            assert p.stream == "current_cuda_stream"
            staged = p in (separate, combined)
            assert p.wire_bytes == ((420, 420) if staged else compact)
            assert p.staging_bytes == ((256 << 10,)*2 if staged else (0, 0))
            assert p.cacheable_bytes == p.staging_bytes
        assert keep.device_scratch_bytes == sum(compact)
        assert upload.device_scratch_bytes == fused.device_scratch_bytes == sum(compact)
        assert not fused.retained_fx and fused.completion == "blocking_h2d_then_triton"
        assert fused.copy_modes == upload.copy_modes
        assert upload.copy_modes == ("contiguous", "contiguous")
        assert not upload.fill_modes and not upload.zero_bytes
        assert separate.device_scratch_bytes == 840
        assert all(not p.device_scratch_bytes for p in (combined, *direct))
        for plan, mode in zip(direct, MODES, strict=True):
            expected = expected_plan(fn, mode)
            assert plan.copy_modes == tuple(expected["copy_modes"])
            assert plan.fill_modes == tuple(expected["fill_modes"])
            assert plan.zero_bytes == expected["zero_bytes"]
        assert str(gm.graph) == original
        assert not backend.stats()["live_handles"] and not backend.stats()["runtime_executions"]
    finally:
        backend.close()


def test_stack_force_requires_one_verified_region(compiler):
    with pytest.raises(ValueError, match="stack_plan"):
        RelocBackend(compute_backend="inductor", stack_plan="unknown")
    with pytest.raises(ValueError, match="stack_h2d"):
        RelocBackend(compute_backend="inductor", stack_plan=KEEP, stack_h2d="direct")
    with pytest.raises(ValueError, match="inductor"):
        RelocBackend(stack_plan=KEEP)

    def escaping(a, b):
        x = a.to("cuda:0")
        return torch.stack([x, b.to("cuda:0")]), x

    backend = RelocBackend(compiler=compiler, compute_backend="inductor", stack_plan=DIRECT[0])
    try:
        with torch.inference_mode(), pytest.raises(UnsupportedRecipe, match="stack_region"):
            backend(torch.fx.symbolic_trace(escaping), images(equal))

        def left(a, b):
            return torch.stack([pad(a.to("cuda:0"), (3, 0)), b.to("cuda:0")])

        gm = torch.fx.symbolic_trace(left)
        a, b = images(equal)
        args = (a[:, :, :4].contiguous(), b)
        plans = backend.stack_plans(gm, args)
        assert [p.rejection for p in plans] == [None]*3 + ["direct_stack_layout"]*4 + [None, "direct_stack_layout"]
        with torch.inference_mode(), pytest.raises(UnsupportedRecipe, match="direct_stack_layout"):
            backend(gm, args)
        assert not backend.stats()["live_handles"] and not backend.stats()["inductor_compiles"]
    finally:
        backend.close()


@pytest.mark.parametrize("choice", [SEPARATE, STACK])
def test_stack_budget_checks_both_rings_before_submission(compiler, choice):
    from reloc_torch import TransferResources

    # COCO pair 0. Padding width and padding height produce different
    # coalesced outer rows, despite equal padded slot sizes.
    def original(a, b):
        return torch.stack([pad(a.to("cuda:0"), (0, 821, 0, 0)),
                            pad(b.to("cuda:0"), (0, 0, 0, 1002))])

    gm = torch.fx.symbolic_trace(original)
    args = (torch.empty(3, 1333, 512), torch.empty(3, 331, 1333))
    with TransferResources(max_live_staging_bytes=18 << 20, max_retained_bytes=0) as resources:
        backend = RelocBackend(compiler=compiler, compute_backend="inductor", stack_plan=choice,
                               transfer_resources=resources)
        try:
            keep, separate, combined, *direct = backend.stack_plans(gm, args)
            assert sum(keep.wire_bytes) == 13_484_628
            assert all(p.rejection is None for p in (keep, *direct))
            for p in (separate, combined):
                assert p.staging_bytes[0] <= 18 << 20 < p.staging_bytes[1]
                assert p.cacheable_bytes == (0, 0)
                assert p.rejection == "resource_limit"
            with torch.inference_mode(), pytest.raises(UnsupportedRecipe, match="resource_limit"):
                backend(gm, args)
            assert not resources.stats()["requests"]
            assert not backend.stats()["live_handles"]
        finally:
            backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [pair, reverse, equal])
@pytest.mark.parametrize("choice", PLANS)
def test_force_stack_once(cuda_device, fn, choice):
    from reloc_torch.compat import fx_kind

    backend = RelocBackend(compute_backend="inductor", stack_plan=choice)
    captures = []

    def capture(gm, example_inputs):
        run = backend(gm, example_inputs)
        captures.append(run)
        return run

    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(fn)
            if fn is reverse:
                a, b = a.pin_memory(), b.pin_memory()
            run = torch.compile(fn, backend=capture, fullgraph=True, dynamic=False)
            first = run(a, b)
            expected = fn(a, b)
            a.add_(4)
            b.sub_(3)
            second = run(a, b)
            assert first.data_ptr() != second.data_ptr()
            for actual, ref in ((first, expected), (second, fn(a, b))):
                assert actual.device == ref.device and actual.stride() == ref.stride()
                assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
        captured, = captures
        count = 0 if choice == KEEP else 2 if choice == SEPARATE else 1
        assert len(captured.handles) == count
        kinds = [fx_kind(n) for n in captured.rewritten.graph.nodes]
        assert kinds.count("stack") == int(choice in (KEEP, SEPARATE, COMPACT))
        assert kinds.count("pad") == (2 if choice in (KEEP, COMPACT) and fn is not equal else 0)
        stats = backend.stats()
        assert stats["inductor_executions"] == 2
        assert stats["runtime_executions"] == 2*count and not stats["fallbacks"]
        if choice == KEEP:
            assert captured.original is captured.rewritten and not stats["plan_compiles"]
        elif choice in (COMPACT, FUSED):
            op = "compact_stack" if choice == COMPACT else "stack_transfer"
            assert captured.rewritten.code.count(f"reloc_torch.{op}.default") == 1
            assert "transfer" not in kinds
            assert stats["compact_stack_payload_bytes"] == 2*(a.nbytes + b.nbytes)
            assert stats["compact_stack_copy_calls"] == 4
            assert not stats["staging_decisions"] and not stats["async_h2d_bytes"]
        elif choice in DIRECT:
            assert stats["direct_stack_last"] == expected_plan(fn, MODES[DIRECT.index(choice)])
        else:
            assert sum(stats["staging_decisions"].values()) == 4
    finally:
        backend.close()


def test_staging_uses_configured_ring_and_worker_limits(compiler):
    from reloc_torch import TransferResources

    gm = torch.fx.symbolic_trace(pair)
    with TransferResources(max_background_workers=0) as resources:
        backend = RelocBackend(compiler=compiler, compute_backend="inductor", transfer_resources=resources,
                               transfer_options={"gather_threads": 2})
        try:
            plans = backend.stack_plans(gm, images(pair))
            assert [p.rejection for p in plans] == [None, "resource_limit", "resource_limit"] + [None]*6
        finally:
            backend.close()
    backend = RelocBackend(compiler=compiler, compute_backend="inductor", transfer_resources=None)
    try:
        _, separate, combined, *_ = backend.stack_plans(gm, images(pair))
        for p in (separate, combined):
            assert p.staging_bytes == (420, 420) and p.cacheable_bytes == (0, 0)
    finally:
        backend.close()


def test_stack_plans_do_not_route_through_prepared_execution(compiler):
    backend = RelocBackend(compiler=compiler, compute_backend="inductor", prepared_execution=True)
    try:
        plans = backend.stack_plans(torch.fx.symbolic_trace(pair), images(pair))
        assert [p.rejection for p in plans] == [None, "stack_placement"] + [None]*7
    finally:
        backend.close()


def test_stack_guard_checks_both_storage_spans_before_inductor(monkeypatch):
    from reloc_torch import compat

    called = []
    monkeypatch.setattr(compat, "compile_inductor", lambda *args: lambda *xs: called.append(xs))
    backend = RelocBackend(compute_backend="inductor", stack_plan=KEEP)
    try:
        with torch.inference_mode():
            a, b = images(pair)
            run = backend(torch.fx.symbolic_trace(pair), (a, b))
            b.untyped_storage().resize_(b.nbytes - 4)
            with pytest.raises(UnsupportedRecipe, match="stack_source"):
                run(a, b)
            assert not called
    finally:
        backend.close()


@pytest.mark.gpu
def test_forced_separate_never_substitutes_a_transfer(cuda_device, monkeypatch):
    from reloc_torch import compat

    # Exercise the actual custom ops with a deterministic order and inject
    # an adapter failure after the first image has completed.
    monkeypatch.setattr(compat, "compile_inductor", lambda graph, inputs, options: graph)
    backend = RelocBackend(compute_backend="inductor", stack_plan=SEPARATE)
    try:
        with torch.inference_mode():
            a, b = images(pair)
            run = backend(torch.fx.symbolic_trace(pair), (a, b))
            bad = b.transpose(1, 2).contiguous().transpose(1, 2)
            with pytest.raises(UnsupportedRecipe, match="stack_source"):
                run(a, bad)
            assert backend.stats()["runtime_executions"] == 0
            preflight = backend.runtime.preflight

            def reject_second(compiled, src, *args, **kwargs):
                if src is b:
                    raise UnsupportedRecipe("second_upload", "injected failure")
                return preflight(compiled, src, *args, **kwargs)

            monkeypatch.setattr(backend.runtime, "preflight", reject_second)
            with pytest.raises(UnsupportedRecipe, match="second_upload"):
                run(a, b)
            assert backend.stats()["runtime_executions"] == 1
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()


def test_compact_stack_validates_both_regions_before_copy(compiler):
    a, b = images(reverse)
    artifact = compiler.compile(recipe(reverse, (a, b)))
    program = artifact.window._program
    with pytest.raises(pyreloc.BindError):
        program.bind_compact_stack([0, b.nbytes])  # expected padded slot offsets
    layout = program.bind_compact_stack(artifact.offsets)
    assert layout.offsets == [0, b.nbytes]
    assert layout.stack_plan == dict(copy_modes=["contiguous"]*2, copy_calls=2, fill_modes=[], zero_bytes=0)
    out = torch.full((a.numel() + b.numel(),), 123.)
    with pytest.raises(pyreloc.BindError):
        layout.execute([host(b), host(a.transpose(1, 2))], host(out), 0, (b, a, out))
    assert (out == 123).all()
    layout.execute([host(b), host(a)], host(out), 0, (b, a, out))
    expected = torch.cat([b.flatten(), a.flatten()])
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("choice", [COMPACT, FUSED])
def test_compact_stack_scratch_budget(compiler, choice):
    args = images(pair)
    size = sum(x.nbytes for x in args)
    gm = torch.fx.symbolic_trace(pair)
    for invalid in (-1, True, 1.1):
        with pytest.raises(ValueError, match="stack_scratch_bytes"):
            RelocBackend(stack_scratch_bytes=invalid)
    for cap in (0, size-1, size):
        backend = RelocBackend(compiler=compiler, compute_backend="inductor", stack_plan=choice,
                               stack_scratch_bytes=cap)
        try:
            *other, upload, fused = backend.stack_plans(gm, args)
            assert upload.rejection == fused.rejection
            compact = upload if choice == COMPACT else fused
            assert compact.device_scratch_bytes == size < compact.output_bytes
            assert not any(p.rejection for p in other)
            assert compact.rejection == ("stack_scratch_limit" if cap < size else None)
            if cap < size:
                with torch.inference_mode(), pytest.raises(UnsupportedRecipe, match="stack_scratch_limit"):
                    backend(gm, args)
                assert not backend.stats()["live_handles"] and not backend.stats()["inductor_compiles"]
        finally:
            backend.close()


@pytest.mark.gpu
def test_compact_stack_keeps_pad_semantics_and_operand_order(cuda_device):
    def swapped(a, b):
        # Transfer a first, but put b in the first slot. Leave nonzero
        # fills and left/top padding entirely to the original FX.
        x = pad(a.to("cuda:0"), (3, 0), value=-3.5)
        y = pad(b.to("cuda:0"), (0, 0, 2, 0), value=2.5)
        return torch.stack([y, x])

    backend = RelocBackend(compute_backend="inductor", stack_plan=COMPACT)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(pair)
            run = torch.compile(swapped, backend=backend, fullgraph=True, dynamic=False)
            expected = swapped(a, b)
            out = run(a, b)
            a.zero_()
            b.zero_()
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
            assert backend.stats()["compact_stack_copy_calls"] == 2
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("choice", [COMPACT, FUSED])
def test_compact_stack_no_retry_after_submission(cuda_device, monkeypatch, choice):
    from reloc_torch import compat, fast

    monkeypatch.setattr(fast, "_load_native_views", lambda: None)

    monkeypatch.setattr(compat, "compile_inductor", lambda graph, inputs, options: graph)
    backend = RelocBackend(compute_backend="inductor", stack_plan=choice)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(pair)
            run = backend(torch.fx.symbolic_trace(pair), (a, b))
            with pytest.raises(UnsupportedRecipe, match="stack_source"):
                run(a, b.transpose(1, 2))
            assert not backend.stats()["runtime_executions"]
            execute = pyreloc.PlacementLayout.execute
            calls = []

            def failed(layout, inputs, out, stream, owners):
                calls.append(stream)
                assert owners[0] is a and owners[1] is b
                assert owners[2].nbytes == a.nbytes + b.nbytes
                execute(layout, inputs, out, stream, owners)
                raise RuntimeError("late compact failure")

            monkeypatch.setattr(pyreloc.PlacementLayout, "execute", failed)
            with pytest.raises(RuntimeError, match="late compact failure"):
                run(a, b)
            assert calls == [torch.cuda.current_stream().cuda_stream]
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_native_compact_checks_all_storage_before_copy(cuda_device, compiler):
    ext = pytest.importorskip("pyreloc._pyreloc_torch")
    a, b = images(pair)
    artifact = compiler.compile(recipe(pair, (a, b))).with_compact_stack()
    layout = artifact.compact_stack
    with pytest.raises(ValueError, match="scratch"):
        ext.CompactPlacement(layout, 0, layout.pitch - 1)
    with pytest.raises(ValueError, match="compact"):
        ext.CompactPlacement(artifact.window._program.bind_padded_stack(artifact.offsets), 0, 4096)
    prepared = ext.CompactPlacement(layout, 0, layout.pitch)
    out = torch.full(artifact.compact_shape, -4., device="cuda:0")

    def displaced(x):
        return torch.empty(x.numel()+1, device=x.device)[1:].view_as(x)

    short = b.clone()
    short.untyped_storage().resize_(short.nbytes - 4)
    for bad in (short, displaced(b), b.double(), b.transpose(1, 2), b._neg_view(), b.cuda()):
        with pytest.raises(ValueError):
            prepared.execute([a, bad], out)
        assert (out == -4).all()
    with pytest.raises(ValueError, match="offset"):
        prepared.execute([displaced(a), b], out)
    with pytest.raises(ValueError, match="offset"):
        prepared.execute([a, b], displaced(out))
    with pytest.raises(ValueError, match="metadata"):
        prepared.execute([a, b], out.cpu())
    small = out.clone()
    small.untyped_storage().resize_(small.nbytes - 4)
    with pytest.raises(ValueError, match="storage"):
        prepared.execute([a, b], small)
    assert (out == -4).all()


@pytest.mark.gpu
@pytest.mark.parametrize("choice", [COMPACT, FUSED])
def test_native_compact_reuses_only_geometry(cuda_device, monkeypatch, choice):
    import weakref
    from reloc_torch import compat, transport

    ext = pytest.importorskip("pyreloc._pyreloc_torch")
    monkeypatch.setattr(compat, "compile_inductor", lambda graph, inputs, options: graph)
    backend = RelocBackend(compute_backend="inductor", stack_plan=choice)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(reverse)
            run = backend(torch.fx.symbolic_trace(reverse), (a, b))
            b = b.clone()  # Keep the runtime owner distinct from example inputs.
            monkeypatch.setattr(transport, "_storage_view", lambda *args: pytest.fail("rebuilt view"))
            monkeypatch.setattr(transport, "ConcreteDescriptor", lambda *args: pytest.fail("rebuilt descriptor"))
            first = run(a, b)
            expected = reverse(a, b)
            a.add_(3)
            previous = weakref.ref(b)
            b = torch.nn.Parameter(b.clone().sub_(2))
            assert previous() is None
            with torch.cuda.stream(torch.cuda.Stream()):
                second = run(a, b)
                torch.cuda.current_stream().synchronize()
            assert first.data_ptr() != second.data_ptr()
            for actual, ref in ((first, expected), (second, reverse(a, b))):
                assert actual.device == ref.device and actual.stride() == ref.stride()
                assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))

            execute = ext.CompactPlacement.execute

            def failed(self, inputs, out):
                execute(self, inputs, out)
                assert torch.cuda.current_stream().query()
                raise RuntimeError("late native failure")

            monkeypatch.setattr(ext.CompactPlacement, "execute", failed)
            with pytest.raises(RuntimeError, match="late native failure"):
                run(a, b)
            assert backend.stats()["runtime_executions"] == 3
            assert not backend.stats()["fallbacks"]
            run.release()
            with pytest.raises(RuntimeError, match="unknown or closed"):
                run(a, b)
    finally:
        backend.close()


def test_compact_storage_rejects_overlaps_and_short_spans(compiler):
    # No CUDA allocation needed. The build-only harness supplies storage
    # addresses directly, including aliases that Torch cannot safely create.
    harness = pytest.importorskip("_reloc_transfer_test")
    a, b = images(pair)
    layout = compiler.compile(recipe(pair, (a, b))).with_compact_stack().compact_stack
    buffers = [(4096, a.nbytes, 0), (8192, b.nbytes, 0), (16384, layout.pitch, 0)]

    def rejected(index, replacement, reason):
        live = buffers.copy()
        live[index] = replacement
        assert reason in harness.reject_compact_storage(layout, live)

    for i, (base, size, _) in enumerate(buffers):
        rejected(i, (base, size+4, 4), "zero storage offset")
        rejected(i, (base, size-1, 0), "does not fit")
        rejected(i, (base+1, size, 0), "unaligned")
    for base, size, _ in buffers[:2]:
        rejected(2, (base+size-4, layout.pitch, 0), "overlaps")


def test_compact_fake_metadata_without_live_handle():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from reloc_torch.ops import COMPACT_STACK_OP

    with FakeTensorMode():
        sources = [torch.empty(3, 5, 4), torch.empty(3, 3, 7)]
        out = COMPACT_STACK_OP(sources, "missing", [123], torch.device("cuda:0"))
        assert out.shape == (123,) and out.stride() == (1,) and out.storage_offset() == 0
        assert out.device == torch.device("cuda:0") and out.dtype == torch.float32


@pytest.mark.gpu
def test_fused_stack_corners_and_reordered_uploads(cuda_device):
    def swapped(a, b):
        x = pad(a.to("cuda:0"), (0, 3, 0, 2))
        y = b.to("cuda:0")
        return torch.stack([y, x])

    backend = RelocBackend(compute_backend="inductor", stack_plan=FUSED)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a, b = images(corners)
            a.view(torch.int32)[0, 1, 1] = 0x7fc01234
            run = torch.compile(swapped, backend=backend, fullgraph=True, dynamic=False)
            expected = swapped(a, b)
            out = run(a, b)
            a.zero_()
            b.zero_()
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
            assert backend.stats()["compact_stack_copy_calls"] == 2
    finally:
        backend.close()


def test_fused_rejects_nonzero_padding_before_registration(compiler):
    def filled(a, b):
        return torch.stack([pad(a.to("cuda:0"), (0, 3, 0, 2), value=1.), b.to("cuda:0")])

    backend = RelocBackend(compiler=compiler, compute_backend="inductor", stack_plan=FUSED)
    try:
        gm = torch.fx.symbolic_trace(filled)
        args = images(corners)
        *_, b1, b2 = backend.stack_plans(gm, args)
        assert b1.rejection is None and b2.rejection == "direct_stack_layout"
        with torch.inference_mode(), pytest.raises(UnsupportedRecipe, match="direct_stack_layout"):
            backend(gm, args)
        assert not backend.stats()["live_handles"] and not backend.stats()["runtime_executions"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_fused_stack_does_not_retry_layout(cuda_device, monkeypatch):
    from reloc_torch import _stack_triton, compat

    prepare = _stack_triton.prepare
    calls = []

    def wrap(*args):
        shape, device, launch = prepare(*args)

        def fail(backing, result):
            calls.append(torch.cuda.current_stream())
            launch(backing, result)
            raise RuntimeError("late layout failure")

        return shape, device, fail

    monkeypatch.setattr(_stack_triton, "prepare", wrap)
    monkeypatch.setattr(compat, "compile_inductor", lambda graph, inputs, options: graph)
    backend = RelocBackend(compute_backend="inductor", stack_plan=FUSED)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            args = images(pair)
            run = backend(torch.fx.symbolic_trace(pair), args)
            with pytest.raises(RuntimeError, match="late layout failure"):
                run(*args)
            assert calls == [torch.cuda.current_stream()]
            assert backend.stats()["compact_stack_copy_calls"] == 2
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()
