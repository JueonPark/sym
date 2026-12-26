"""Verified explicit-axis take_along_dim with compact runtime indices."""
import hashlib

import pytest
import torch

import pyreloc
from reloc_torch import PreparedExecutionPolicy, RelocBackend, UnsupportedRecipe
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.indexed_artifact import admit
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import TakeAlongDim
from reloc_torch.transport import _storage_view


def case(x, ids):
    return torch.take_along_dim(x, ids, dim=-1).half().cuda()


def rows(x, ids):
    return x.take_along_dim(ids, -2).cuda()


def recipe(fn, x, ids):
    report = import_graph(torch.fx.symbolic_trace(fn), (x, ids))
    assert not report.exclusions
    candidate, = report.candidates
    assert isinstance(candidate.recipe.operations[0], TakeAlongDim)
    return candidate.recipe


def operands(axis, shared):
    x = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    ids = torch.tensor([[-1, 0, 7, 7, -15, 2**63 - 1, -2**63, 4]])
    if shared == "source":
        x = x[:1]
    if shared != "indices":
        ids = ids.repeat(5, 1)
        ids[1:, 0] = torch.arange(4)
    if axis == 0:
        x, ids = x.t().clone(memory_format=torch.contiguous_format), ids.t().clone(
            memory_format=torch.contiguous_format)
    return x, ids


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("shared", ["source", "indices", "neither"])
@pytest.mark.parametrize("src,dst", [(torch.float32, torch.float16), (torch.float16, torch.float32),
                                     (torch.float32, torch.float32), (torch.float16, torch.float16)])
def test_compact_snapshot(compiler, axis, shared, src, dst):
    x, ids = operands(axis, shared)
    x = x.to(src)

    def fn(x, ids):
        y = torch.take_along_dim(input=x, indices=ids, dim=axis)
        return y.cuda() if src == dst else y.to(dtype=dst).cuda()

    r = recipe(fn, x, ids)
    assert f"reloc.take_along_dim %x, %indices axis {axis}" in emit_mlir(r)
    a = CompiledRecipe.from_bytes(compiler.compile(r).to_bytes())
    assert a.recipe == r
    assert a.manifest["take_along_dim"]["axis"] == a.decoded_plan.metadata["axis"] == axis
    assert a.decoded_plan.metadata["take_along_dim"]
    view = _storage_view(x, "host", -1)
    for _ in range(2):
        expected = torch.take_along_dim(x, ids, dim=axis).to(dst)
        bound = pyreloc.bind_indexed(a.decoded_plan, a.bind_values(x, ids), (
            "int64", list(ids.shape), ids.numpy().tobytes()))
        assert bound.indices == ids.remainder(x.size(axis)).flatten().tolist()
        ids.fill_(-2)
        program = pyreloc.prepare_index_select_program(bound, view)
        out = torch.empty_like(expected)
        request = pyreloc.prepare_dispatch(program, view, _storage_view(out, "host", -1), "h2d")
        report = pyreloc.execute_dispatch(request, gather_threads=3)
        torch.testing.assert_close(out, expected, check_stride=True, atol=0, rtol=0)
        assert report["source_bytes"] == x.nbytes
        assert report["parameter_bytes"] == ids.nbytes
        assert report["payload_bytes_transferred"] == out.nbytes


def test_distinguish_from_gather(compiler):
    x, ids = operands(1, "neither")
    r = recipe(case, x, ids)
    assert r == recipe(lambda x, i: x.take_along_dim(i, axis=1).half().cuda(), x, ids)
    assert r == recipe(lambda x, i: torch.ops.aten.take_along_dim.default(x, i, 1).half().cuda(), x, ids)
    a = compiler.compile(r)
    # A gather with the very same shapes would reject the wrapped indices.
    changed = bytearray(a.plan_bytes)
    changed[-2] ^= 0x80
    manifest = dict(a.manifest, plan_sha256=hashlib.sha256(changed).hexdigest())
    with pytest.raises(RuntimeError, match="wire selection"):
        admit(r, emit_mlir(r).encode(), bytes(changed), manifest)
    manifest = dict(a.manifest, take_along_dim=dict(a.manifest["take_along_dim"], axis=0))
    with pytest.raises(RuntimeError, match="selection/policy"):
        admit(r, emit_mlir(r).encode(), a.plan_bytes, manifest)


def test_wire_rechecks_broadcast(compiler):
    x, ids = operands(1, "indices")
    x = x[:1]  # Keep the row extent equal when changing the selected axis.
    a = compiler.compile(recipe(case, x, ids))
    changed = bytearray(a.plan_bytes)
    # Swapping axes requires broadcasting widths 7 and 8.
    changed[-5] = 0
    with pytest.raises(pyreloc.DecodeError, match="incompatible take_along_dim broadcast"):
        pyreloc.load_indexed_plan(bytes(changed))
    changed[-5] = 2
    with pytest.raises(pyreloc.DecodeError):
        pyreloc.load_indexed_plan(bytes(changed))
    with pytest.raises(pyreloc.BindError, match="byte size"):
        pyreloc.bind_indexed(a.decoded_plan, {}, ("int64", list(ids.shape),
            ids.expand(5, 8).numpy().tobytes()))


def mutate(x, ids):
    ids.fill_(1)
    return case(x, ids)


@pytest.mark.parametrize("fn,x,ids,reason", [
    (case, torch.ones(2, 3), torch.zeros(3, 2, dtype=torch.long), "take_along_dim_shape"),
    (rows, torch.ones(2, 3), torch.zeros(2, 2, dtype=torch.long), "take_along_dim_shape"),
    (case, torch.ones(2, 3), torch.zeros(1, 2, dtype=torch.int32), "take_along_dim_index"),
    (case, torch.ones(2, 3), torch.zeros(1, 0, dtype=torch.long), "empty_tensor"),
    (case, torch.ones(3), torch.zeros(1, dtype=torch.long), "take_along_dim_rank"),
    (case, torch.ones(2, 3), torch.zeros(3, 2, dtype=torch.long).t(), "take_along_dim_index_layout"),
    (case, torch.ones(3, 2).t(), torch.zeros(1, 2, dtype=torch.long), "source_layout"),
    (case, torch.ones(2, 3), torch.zeros(2, 2, dtype=torch.long)[1:], "take_along_dim_index_layout"),
    (mutate, torch.ones(2, 3), torch.zeros(1, 2, dtype=torch.long), "mutation"),
    (lambda x, i: x.take_along_dim(i, 2).cuda(), torch.ones(2, 3),
     torch.zeros(1, 2, dtype=torch.long), "take_along_dim_axis"),
    (lambda x, i: torch.take_along_dim(x, i, 1, out=x).cuda(), torch.ones(2, 3),
     torch.zeros(1, 2, dtype=torch.long), "take_along_dim_out"),
    (lambda x, i: torch.take_along_dim(x, i, dim=None).cuda(), torch.ones(2, 3),
     torch.zeros(1, 2, dtype=torch.long), "take_along_dim_flatten"),
])
def test_retain_graph(fn, x, ids, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        assert backend(gm, (x, ids)).rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert not backend.stats()["plan_compiles"]
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("fn,axis", [(case, 1), (rows, 0)])
@pytest.mark.parametrize("shared", ["source", "indices"])
@pytest.mark.parametrize("prepared", [False, True])
def test_rebind_on_caller_stream(cuda_device, fn, axis, shared, prepared):
    policy = PreparedExecutionPolicy(min_bytes=0, min_reuses=0) if prepared else False
    backend = RelocBackend(compute_backend="inductor", prepared_execution=policy)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x, ids = operands(axis, shared)
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            expected = fn(x, ids)
            first = run(x, ids)
            ids.fill_(x.size(axis) + 1)
            second = run(x, ids)
            assert first.untyped_storage() is not second.untyped_storage()
            torch.testing.assert_close(first, expected, check_stride=True, rtol=0, atol=0)
            torch.testing.assert_close(second, fn(x, ids), check_stride=True, rtol=0, atol=0)
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["folded_executions"] == stats["native_executions"] == 2
            assert stats["dispatches"] == {"cpu_reference": 2}
            assert not stats["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_flatten_keeps_torch_bounds(cuda_device):
    def flatten(x, ids):
        return torch.take_along_dim(x, ids).cuda()

    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ids = torch.tensor([[11, 0], [2, 2]])
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(flatten)
        run = backend(gm, (x, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x, ids), flatten(x, ids), check_stride=True)
        for invalid in (-1, 12):
            ids[0, 0] = invalid
            with pytest.raises(RuntimeError, match="out of bounds"):
                run(x, ids)
        assert "take_along_dim_flatten" in backend.stats()["exclusions"]
        assert not backend.stats()["folded_executions"]
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected take_along_dim")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x, ids = operands(1, "indices")
        gm = torch.fx.symbolic_trace(case)
        run = backend(gm, (x, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x, ids), case(x, ids), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("axis,fn", [(0, rows), (1, case)])
def test_broadcast_chunk_crosses_rows(compiler, cuda_device, axis, fn):
    from reloc_torch import TransferResources, dispatch
    from reloc_torch.index_select import prepare_index_select_transfer

    x, ids = operands(axis, "indices")
    a = compiler.compile(recipe(fn, x, ids))
    with TransferResources() as owner:
        request = prepare_index_select_transfer(a, x, ids, cuda_device, threads=3)
        result = dispatch.execute_typed_transfer(
            request, resources=owner, n_buffers=2, chunk_size=7 * (2 if axis else 4), pinning="pinned")
        torch.testing.assert_close(result.tensor, fn(x, ids), rtol=0, atol=0, check_stride=True)
        assert result.report["host_chunks"] == 6
        assert result.report["parameter_bytes"] == ids.nbytes


@pytest.mark.gpu
def test_dynamic_broadcast(cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(case, backend=backend, fullgraph=True, dynamic=True)
            for n, k in [(8, 4), (6, 9), (10, 5)]:
                x, ids = torch.randn(n, 7), torch.randint(-25, 25, (1, k))
                torch.testing.assert_close(run(x, ids), case(x, ids), check_stride=True, atol=0, rtol=0)
            assert backend.stats()["folded_executions"] == 3
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()
