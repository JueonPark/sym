"""A compiler-owned matrix gather with live index values."""
import pytest
import torch

import pyreloc
from reloc_torch import PreparedExecutionPolicy, RelocBackend, UnsupportedRecipe
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.indexed_artifact import admit
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import Gather
from reloc_torch.transport import _storage_view


def case(x, ids):
    return torch.gather(x, -1, ids).half().cuda()


def rows(x, ids):
    return x.gather(0, ids).to("cuda:0")


def recipe(fn, x, ids):
    report = import_graph(torch.fx.symbolic_trace(fn), (x, ids))
    assert not report.exclusions
    candidate, = report.candidates
    assert isinstance(candidate.recipe.operations[0], Gather)
    return candidate.recipe


def bind(a, ids):
    return pyreloc.bind_indexed(a.decoded_plan, {}, (
        str(ids.dtype).split(".")[-1], list(ids.shape), ids.numpy().tobytes()))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("src,dst", [
    (torch.float32, torch.float16), (torch.float16, torch.float32),
    (torch.float32, torch.float32), (torch.float16, torch.float16),
])
def test_live_matrix_with_shrunk_other_axis(compiler, dtype, axis, src, dst):
    x = torch.arange(40, dtype=src).reshape(8, 5)
    ids = torch.tensor([[4, 0, 4, 1, 2, 3, 1], [0, 4, 2, 1, 1, 0, 2]], dtype=dtype)
    if axis == 0:
        ids = torch.cat((ids.t(), ids.t())).contiguous()

    def fn(x, ids):
        y = torch.gather(input=x, dim=axis, index=ids)
        return y.to("cuda:0") if src == dst else y.to(dtype=dst).to("cuda:0")

    r = recipe(fn, x, ids)
    a = compiler.compile(r)
    assert "reloc.gather %x, %indices axis " + str(axis) in emit_mlir(r)
    assert a.manifest["gather"]["axis"] == a.decoded_plan.metadata["axis"] == axis
    assert a.manifest["logical_destination"]["shape"] == a.manifest["gather"]["indices"]["shape"]
    a = CompiledRecipe.from_bytes(a.to_bytes())
    assert a.recipe == r and a.bind_values(x, ids) == {}
    view = _storage_view(x, "host", -1)
    for _ in range(2):
        expected = x.gather(axis, ids).to(dst)
        bound = bind(a, ids)
        assert bound.indices == ids.flatten().tolist()
        ids.add_(1).remainder_(x.size(axis))
        program = pyreloc.prepare_index_select_program(bound, view)
        out = torch.empty_like(expected)
        request = pyreloc.prepare_dispatch(program, view, _storage_view(out, "host", -1), "h2d")
        report = pyreloc.execute_dispatch(request, gather_threads=3)
        torch.testing.assert_close(out, expected, check_stride=True, atol=0, rtol=0)
        assert report["source_bytes"] == x.nbytes
        assert report["payload_bytes_transferred"] == out.nbytes


def test_aten_and_method_spellings(compiler):
    x, ids = torch.randn(8, 5), torch.zeros(3, 2, dtype=torch.long)
    r = recipe(case, x, ids)
    assert r == recipe(lambda x, ids: x.gather(dim=1, index=ids).half().cuda(), x, ids)
    assert r == recipe(lambda x, ids: torch.ops.aten.gather.default(x, 1, ids).half().cuda(), x, ids)
    a = compiler.compile(r)
    manifest = dict(a.manifest, gather=dict(a.manifest["gather"], axis=0))
    with pytest.raises(RuntimeError, match="selection/policy"):
        admit(r, emit_mlir(r).encode(), a.plan_bytes, manifest)
    # The axis is also validated in the decoded plan, independently of JSON.
    import hashlib
    changed = bytearray(a.plan_bytes)
    changed[-5] = 0
    manifest = dict(a.manifest, plan_sha256=hashlib.sha256(changed).hexdigest())
    with pytest.raises(RuntimeError, match="wire selection"):
        admit(r, emit_mlir(r).encode(), bytes(changed), manifest)


@pytest.mark.parametrize("axis", [0, 1])
def test_axis_bounds_before_native_dispatch(compiler, axis):
    x = torch.randn(6, 4)
    ids = torch.zeros(2, 3, dtype=torch.int64)
    a = compiler.compile(recipe(rows if axis == 0 else case, x, ids))
    for invalid in (-1, x.size(axis)):
        ids[0, 0] = invalid
        with pytest.raises(pyreloc.BindError, match="index_out_of_range"):
            bind(a, ids)


def mutate(x, ids):
    ids.fill_(1)
    return case(x, ids)


@pytest.mark.parametrize("fn,x,ids,reason", [
    (case, torch.ones(2, 3), torch.zeros(0, 2, dtype=torch.long), "empty_tensor"),
    (case, torch.ones(1, 3), torch.zeros(2, 2, dtype=torch.long), "gather_shape"),
    (rows, torch.ones(3, 1), torch.zeros(2, 2, dtype=torch.long), "gather_shape"),
    (rows, torch.ones(3), torch.zeros(2, dtype=torch.long), "gather_rank"),
    (case, torch.ones(2, 3), torch.zeros(2, 2), "gather_index"),
    (case, torch.ones(2, 3), torch.zeros(2, 2, dtype=torch.long).t(), "gather_index_layout"),
    (case, torch.ones(3, 2).t(), torch.zeros(2, 2, dtype=torch.long), "source_layout"),
    (case, torch.ones(2, 3), torch.zeros(3, 2, dtype=torch.long)[1:], "gather_index_layout"),
    (case, torch.ones(3, 3)[1:], torch.zeros(2, 2, dtype=torch.long), "source_layout"),
    (mutate, torch.ones(2, 3), torch.zeros(2, 2, dtype=torch.long), "mutation"),
    (lambda x, i: x.gather(2, i).cuda(), torch.ones(2, 3), torch.zeros(2, 2, dtype=torch.long),
     "gather_axis"),
    (lambda x, i: torch.gather(x, 1, i, sparse_grad=True).cuda(), torch.ones(2, 3),
     torch.zeros(2, 2, dtype=torch.long), "gather_sparse_grad"),
    (lambda x, i: torch.gather(x, 1, i, out=x).cuda(), torch.ones(2, 3),
     torch.zeros(2, 2, dtype=torch.long), "gather_out"),
])
def test_rejected_graph(fn, x, ids, reason):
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
@pytest.mark.parametrize("prepared", [False, True])
def test_live_indices_and_bounds(cuda_device, fn, axis, prepared):
    policy = PreparedExecutionPolicy(min_bytes=0, min_reuses=0) if prepared else False
    backend = RelocBackend(compute_backend="inductor", prepared_execution=policy)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.arange(24, dtype=torch.float32).view(6, 4)
            ids = torch.tensor([[3, 0], [1, 1]])
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            ref = fn(x, ids)
            first = run(x, ids)
            ids.fill_(x.size(axis) - 1)
            second = run(x, ids)
            assert first.untyped_storage() is not second.untyped_storage()
            torch.testing.assert_close(first, ref, check_stride=True)
            torch.testing.assert_close(second, fn(x, ids), check_stride=True)
            for invalid in (-1, x.size(axis)):
                ids[0, 0] = invalid
                with pytest.raises(RuntimeError, match="out of bounds"):
                    run(x, ids)
            ids.zero_()
            torch.testing.assert_close(run(x, ids), fn(x, ids))
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["folded_executions"] == stats["native_executions"] == 3
            assert stats["fallbacks"] == {"index_out_of_range": 2}
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected gather")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = torch.randn(6, 4)
        ids = torch.tensor([[3, 0], [1, 1]])
        gm = torch.fx.symbolic_trace(case)
        run = backend(gm, (x, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x, ids), case(x, ids), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(0, 2), (2, 0)])
def test_empty_gather_retained(cuda_device, shape):
    x, ids = torch.randn(4, 5), torch.empty(shape, dtype=torch.long)
    gm = torch.fx.symbolic_trace(case)
    backend = RelocBackend()
    try:
        run = backend(gm, (x, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x, ids), case(x, ids), check_stride=True)
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("axis,fn", [(0, rows), (1, case)])
def test_chunk_can_start_inside_a_logical_row(compiler, cuda_device, axis, fn):
    from reloc_torch import TransferResources, dispatch
    from reloc_torch.index_select import prepare_index_select_transfer

    x = torch.arange(17 * 13, dtype=torch.float32).view(17, 13)
    ids = torch.randint(x.size(axis), (11, 7), dtype=torch.int32)
    a = compiler.compile(recipe(fn, x, ids))
    with TransferResources() as owner:
        request = prepare_index_select_transfer(a, x, ids, cuda_device, threads=3)
        width = 2 if axis else 4
        result = dispatch.execute_typed_transfer(
            request, resources=owner, n_buffers=2, chunk_size=9 * width, pinning="pinned")
        torch.testing.assert_close(result.tensor, fn(x, ids), rtol=0, atol=0, check_stride=True)
        assert result.report["host_chunks"] == 9


@pytest.mark.gpu
def test_dynamic_index_shape(cuda_device):
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(16, 11)
            run = torch.compile(case, backend=backend, fullgraph=True, dynamic=True)
            for shape in ((4, 7), (5, 13), (9, 3)):
                ids = torch.randint(11, shape)
                torch.testing.assert_close(run(x, ids), case(x, ids), check_stride=True, atol=0, rtol=0)
            assert backend.stats()["folded_executions"] == 3
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()
