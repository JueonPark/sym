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
