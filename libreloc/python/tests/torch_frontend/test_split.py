"""Ordered, projected split regions from FX through native execution."""
from dataclasses import replace
from hashlib import sha256

import pytest
import torch

import pyreloc
from reloc_torch import RelocBackend, UnsupportedRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import SplitRecipe
from reloc_torch.transport import _storage_view
from reloc_torch.window_artifact import admit_placement


def partial(x):
    parts = torch.split(x, 3, dim=-2)
    return parts[-1].to("cuda:0"), parts[0].to("cuda:0")


def recipe(fn, x):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    candidate, = report.candidates
    assert isinstance(candidate.recipe, SplitRecipe)
    return candidate.recipe


@pytest.mark.parametrize("op", [torch.split, torch.split_with_sizes, torch.ops.aten.split.sizes,
                                torch.ops.aten.split_with_sizes.default, torch.ops.aten.split.default])
def test_equivalent_partitions(op):
    def explicit(x):
        pieces = op(x, [3, 3, 1], 1)
        return pieces[2].to("cuda:0"), pieces[0].to("cuda:0")

    x = torch.randn(2, 7, 4)
    assert recipe(explicit, x) == recipe(partial, x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_shared_host_source_and_prefix_offsets(compiler, axis, dtype):
    def explicit(x):
        pieces = x.split([3, 0, 3, 1], dim=axis)
        return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0"), pieces[0].to("cuda:0")

    shape = [2, 3, 4]
    shape[axis] = 7
    x = torch.randn(shape, dtype=dtype)
    r = recipe(explicit, x)
    assert "sizes [3, 0, 3, 1] pieces [3, 0, 0]" in emit_mlir(r)
    window = compiler.compile(r).window
    assert len(window.manifest["inputs"]) == 1
    assert [s["base"] for s in window.manifest["results"]] == [6 * x.stride(axis), 0, 0]
    parts = x.split(3, dim=axis)
    expected = [parts[-1], parts[0], parts[0]]
    outputs = [torch.empty(t.shape, dtype=dtype) for t in expected]
    window.execute([x.numpy()], [t.numpy() for t in outputs])
    torch.testing.assert_close(outputs, expected, rtol=0, atol=0)
    program = window._program
    with pytest.raises(pyreloc.BindError):
        program.bind_source(_storage_view(x, "host", -1))
    with pytest.raises(pyreloc.BindError):
        program.bind_sources(_storage_view(x.transpose(0, 1), "host", -1))


def test_valid_artifact_for_different_piece_is_rejected(compiler):
    r = recipe(partial, torch.randn(2, 7, 4))
    wrong = compiler.compile(replace(r, pieces=(2, 1))).window
    mlir = emit_mlir(r).encode()
    manifest = dict(wrong.manifest, input_sha256=sha256(mlir).hexdigest())
    with pytest.raises(UnsupportedRecipe, match="compiled split map"):
        admit_placement(r, mlir, wrong.plan, manifest)


def test_named_arguments_and_aten_uniform():
    def explicit(x):
        pieces = torch.split_with_sizes(input=x, split_sizes=[3, 3, 1], dim=1)
        return pieces[-1].to("cuda:0"), pieces[0].to("cuda:0")

    def uniform(x):
        pieces = torch.ops.aten.split.Tensor(x, 3, 1)
        return pieces[2].to("cuda:0"), pieces[0].to("cuda:0")

    x = torch.randn(2, 7, 4)
    assert recipe(explicit, x) == recipe(uniform, x) == recipe(partial, x)


def out_write(x):
    parts = x.split(3, 1)
    first = parts[0].to("cuda:0")
    torch.add(parts[0], 1, out=parts[0])
    return first


def mutation(x):
    parts = x.split(3, 1)
    first = parts[0].to("cuda:0")
    parts[1].add_(1)
    return first


def escaped(x):
    parts = x.split(3, 1)
    return parts, parts[1].to("cuda:0")


@pytest.mark.parametrize("fn,reason", [
    (lambda x: x.split([0, 7], 1)[0].to("cuda:0"), "split_empty"),
    (lambda x: x.split([1, 2], 1)[0].to("cuda:0"), "split_sizes"),
    (lambda x: x.split([8, -1], 1)[0].to("cuda:0"), "split_sizes"),
    (lambda x: x.split(0, 1)[0].to("cuda:0"), "split_sizes"),
    (lambda x: x.split(x.size(0), 1)[0].to("cuda:0"), "symbolic_split"),
    (lambda x: x.split(3, 1)[0].to("cuda:0", non_blocking=True), "nonblocking_unavailable"),
    (lambda x: x.split(3, 1)[0].to("cuda:0", dtype=torch.float16), "split_destination"),
    (mutation, "mutation"), (out_write, "mutation"), (escaped, "split_tuple_use"),
])
def test_retained_graph(fn, reason):
    gm = torch.fx.symbolic_trace(fn)
    args = (torch.randn(2, 7, 4),)
    backend = RelocBackend()
    try:
        run = backend(gm, args)
        assert run.rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert backend.stats()["plan_compiles"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("pinned", [True, False])
def test_fullgraph_reuse_and_fresh_inputs(cuda_device, pinned):
    def fn(x):
        tail, head = partial(x)
        return tail, head, tail + head

    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            x = torch.randn(2, 7, 4, pin_memory=pinned)
            first = run(x)
            reference = fn(x)
            x.add_(1)
            second = run(x)
            assert first[0].data_ptr() != second[0].data_ptr()
            torch.testing.assert_close(first, reference, rtol=0, atol=0, check_stride=True)
            torch.testing.assert_close(second, fn(x), rtol=0, atol=0, check_stride=True)
        stats = backend.stats()
        assert stats["plan_compiles"] == stats["replaced_regions"] == 1
        assert stats["folded_executions"] == 2 and not stats["fallbacks"]
        assert stats["split_transfers"] == stats["split_copy_calls"] == 4
        assert stats["split_payload_bytes"] == 2 * (first[0].nbytes + first[1].nbytes)
    finally:
        backend.close()


@pytest.mark.gpu
def test_copy_identity_and_live_cpu_view(cuda_device):
    def fn(x):
        parts = torch.split_with_sizes(x, [3, 0, 4], 1)
        view = parts[2]
        a = view.to("cuda:0")
        return view, a, a, view.to("cuda:0")

    x = torch.randn(2, 7, 4)
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(fn), (x,))
        view, a, again, b = run(x)
        assert a is again and a.data_ptr() != b.data_ptr()
        assert view.data_ptr() == x[:, 3:].data_ptr()
        expected = view.clone()
        view.zero_()
        assert not x[:, 3:].count_nonzero()
        torch.testing.assert_close(a.cpu(), expected)
        a.zero_()
        torch.testing.assert_close(b.cpu(), expected)
        assert backend.stats()["split_transfers"] == 2
    finally:
        backend.close()


@pytest.mark.gpu
def test_single_result_live_guard_replays_once(cuda_device):
    def fn(x):
        return x.split(3, 1)[-1].to("cuda:0")

    x = torch.randn(2, 7, 4)
    backend = RelocBackend()
    try:
        run = backend(torch.fx.symbolic_trace(fn), (x,))
        torch.testing.assert_close(run(x), fn(x), check_stride=True)
        changed = x.transpose(0, 2)
        torch.testing.assert_close(run(changed), fn(changed), check_stride=True)
        assert backend.stats()["folded_executions"] == 1
        assert backend.stats()["fallbacks"] == {"unsupported_layout": 1}
    finally:
        backend.close()
