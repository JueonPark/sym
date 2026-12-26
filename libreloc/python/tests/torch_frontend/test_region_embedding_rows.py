"""Automatic read-only embedding, with the full ID shape in the plan."""
import hashlib

import pytest
import torch
import torch.nn.functional as F

import pyreloc
from reloc_torch import PreparedExecutionPolicy, RelocBackend, UnsupportedRecipe
from reloc_torch.artifact import CompiledRecipe
from reloc_torch.fx_import import import_graph
from reloc_torch.indexed_artifact import admit
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.recipe import Embedding
from reloc_torch.transport import _storage_view


def case(weight, ids):
    return F.embedding(ids, weight, padding_idx=0).half().cuda()


def recipe(fn, weight, ids):
    report = import_graph(torch.fx.symbolic_trace(fn), (weight, ids))
    assert not report.exclusions
    candidate, = report.candidates
    assert isinstance(candidate.recipe.operations[0], Embedding)
    return candidate.recipe


def bind(a, weight, ids):
    return pyreloc.bind_indexed(a.decoded_plan, a.bind_values(weight, ids), (
        str(ids.dtype).split(".")[-1], list(ids.shape), ids.numpy().tobytes()))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(6,), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize("src,dst", [(torch.float32, torch.float16), (torch.float16, torch.float32),
                                     (torch.float32, torch.float32), (torch.float16, torch.float16)])
def test_table_and_id_contract(compiler, dtype, shape, src, dst):
    weight = torch.arange(35, dtype=src).reshape(5, 7)
    ids = torch.tensor([4, 0, 4, 3, 0, 2], dtype=dtype).reshape(shape)

    def fn(weight, ids):
        y = F.embedding(input=ids, weight=weight, padding_idx=-1)
        return y.cuda() if src == dst else y.to(dtype=dst).cuda()

    r = recipe(fn, weight, ids)
    assert "reloc.embedding %x, %indices axis 0" in emit_mlir(r)
    a = CompiledRecipe.from_bytes(compiler.compile(r).to_bytes())
    assert a.recipe == r and a.decoded_plan.metadata["embedding"]
    assert a.manifest["embedding"]["axis"] == 0
    view = _storage_view(weight, "host", -1)
    for _ in range(2):
        bound = bind(a, weight, ids)
        assert bound.source_extents == list(weight.shape)
        assert bound.result_extents == [*shape, 7]
        assert bound.indices == ids.flatten().tolist()
        program = pyreloc.prepare_index_select_program(bound, view)
        weight.add_(1)
        expected = F.embedding(ids, weight, padding_idx=-1).to(dst)
        ids.fill_(4)
        out = torch.empty_like(expected)
        request = pyreloc.prepare_dispatch(program, view, _storage_view(out, "host", -1), "h2d")
        report = pyreloc.execute_dispatch(request, gather_threads=3)
        torch.testing.assert_close(out, expected, check_stride=True, atol=0, rtol=0)
        assert report["source_bytes"] == weight.nbytes
        assert report["parameter_bytes"] == ids.nbytes
        assert report["payload_bytes_transferred"] == out.nbytes
    for bad in (-1, 5):
        ids.fill_(bad)
        with pytest.raises(pyreloc.BindError, match="index_out_of_range"):
            bind(a, weight, ids)


def test_wire_mode_and_spellings(compiler):
    w, i = torch.randn(5, 7), torch.tensor([1, 0, 2])
    r = recipe(case, w, i)
    assert r == recipe(lambda w, i: torch.embedding(w, i).half().cuda(), w, i)
    assert r == recipe(lambda w, i: torch.ops.aten.embedding.default(w, i, 0).half().cuda(), w, i)
    a = compiler.compile(r)
    # Clearing the mode on vector IDs would otherwise give a legal index_select.
    changed = bytearray(a.plan_bytes)
    changed[-2] ^= 0x40
    manifest = dict(a.manifest, plan_sha256=hashlib.sha256(changed).hexdigest())
    with pytest.raises(RuntimeError, match="wire selection"):
        admit(r, emit_mlir(r).encode(), bytes(changed), manifest)
    changed[-2] = 0xc0
    with pytest.raises(pyreloc.DecodeError):
        pyreloc.load_indexed_plan(bytes(changed))
    changed = bytearray(a.plan_bytes)
    changed[-5] = 1
    with pytest.raises(pyreloc.DecodeError):
        pyreloc.load_indexed_plan(bytes(changed))


def mutate_ids(w, i):
    i.fill_(1)
    return case(w, i)


def mutate_alias(w, i):
    w.view(-1).add_(1)
    return case(w, i)


def escape(w, i):
    y = F.embedding(i, w)
    return y, y.half().cuda()


def renorm(w, i):
    return F.embedding(i, w, max_norm=1.0).cuda()


@pytest.mark.parametrize("fn,reason", [
    (renorm, "embedding_max_norm"),
    (lambda w, i: F.embedding(i, w, sparse=True).cuda(), "embedding_training"),
    (lambda w, i: F.embedding(i, w, scale_grad_by_freq=True).cuda(), "embedding_training"),
    (lambda w, i: F.embedding(i, w, padding_idx=5).cuda(), "embedding_padding"),
    (lambda w, i: F.embedding(i, w, padding_idx=-6).cuda(), "embedding_padding"),
    (lambda w, i: F.embedding_bag(i, w).cuda(), "embedding_pooling"),
    (lambda w, i: torch.ops.aten.embedding.out(w, i, out=w).cuda(), "embedding_out"),
    (mutate_ids, "mutation"), (mutate_alias, "mutation"), (escape, "escaping_intermediate"),
])
def test_exclusions(fn, reason):
    gm = torch.fx.symbolic_trace(fn)
    backend = RelocBackend()
    try:
        run = backend(gm, (torch.ones(5, 7), torch.zeros(2, 3, dtype=torch.long)))
        assert run.rewritten is gm
        assert reason in backend.stats()["exclusions"]
        assert not backend.stats()["plan_compiles"]
    finally:
        backend.close()


@pytest.mark.parametrize("w,ids,reason", [
    (torch.ones(5, 7, requires_grad=True), torch.tensor([2]), "requires_grad"),
    (torch.ones(5, 7), torch.tensor(2), "embedding_index"),
    (torch.ones(5, 7), torch.ones(2, 3), "embedding_index"),
    (torch.ones(5, 7), torch.zeros(2, 0, dtype=torch.long), "empty_tensor"),
    (torch.ones(5, 7), torch.zeros(3, 2, dtype=torch.long).t(), "embedding_index_layout"),
    (torch.ones(5, 7), torch.zeros(3, 2, dtype=torch.long)[1:], "embedding_index_layout"),
    (torch.ones(7, 5).t(), torch.tensor([2]), "source_layout"),
    (torch.ones(6, 7)[1:], torch.tensor([2]), "source_layout"),
])
def test_unsupported_operands(w, ids, reason):
    gm = torch.fx.symbolic_trace(case)
    backend = RelocBackend()
    try:
        assert backend(gm, (w, ids)).rewritten is (None if w.requires_grad else gm)
        assert reason in backend.stats()["exclusions"]
        assert not backend.stats()["plan_compiles"]
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_current_table_aliases_and_bounds(cuda_device, prepared, dtype):
    policy = PreparedExecutionPolicy(min_bytes=0, min_reuses=0) if prepared else False
    backend = RelocBackend(compute_backend="inductor", prepared_execution=policy)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            table = torch.arange(40, dtype=torch.float32).reshape(8, 5)
            ids = torch.tensor([[0, 7, 7], [3, 7, 0]], dtype=dtype)
            run = torch.compile(case, backend=backend, fullgraph=True, dynamic=False)
            before = run(table, ids)
            expected = case(table, ids)
            table.view(-1)[:5].fill_(123)
            after = run(table, ids)
            assert before.untyped_storage() is not after.untyped_storage()
            torch.testing.assert_close(before, expected, check_stride=True, atol=0, rtol=0)
            torch.testing.assert_close(after, case(table, ids), check_stride=True, atol=0, rtol=0)
            assert after[0, 0].eq(123).all()
            for invalid in (-1, 8):
                ids[0, 0] = invalid
                with pytest.raises((IndexError, RuntimeError), match="index out of range"):
                    run(table, ids)
            ids.fill_(2)
            torch.testing.assert_close(run(table, ids), case(table, ids), check_stride=True)
            stats = backend.stats()
            assert stats["plan_compiles"] == stats["replaced_regions"] == 1
            assert stats["folded_executions"] == stats["native_executions"] == 3
            assert stats["fallbacks"] == {"index_out_of_range": 2}
    finally:
        backend.close()


@pytest.mark.gpu
def test_module_parameter_and_dynamic_ids(cuda_device):
    class Lookup(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(31, 7, padding_idx=0)

        def forward(self, tokens):
            return self.table(tokens).cuda()

    model = Lookup().eval()
    backend = RelocBackend(compute_backend="inductor")
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            run = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
            for shape in ((3, 5), (4, 9), (8, 6)):
                tokens = torch.randint(31, shape)
                tokens[0, 0] = 0
                model.table.weight[0].add_(1)
                torch.testing.assert_close(run(tokens), model(tokens), check_stride=True, atol=0, rtol=0)
            assert backend.stats()["folded_executions"] == 3
            assert not backend.stats()["fallbacks"]
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)])
def test_empty_retains_id_shape(cuda_device, shape):
    w, ids = torch.randn(8, 4), torch.empty(shape, dtype=torch.long)
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(case)
        run = backend(gm, (w, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(w, ids), case(w, ids), check_stride=True)
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_max_norm_retains_mutation(cuda_device):
    w, ids = torch.full((5, 7), 4.0), torch.tensor([[2, 0, 2]])
    ref = w.clone()
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(renorm)
        run = backend(gm, (w, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(w, ids), renorm(ref, ids))
        torch.testing.assert_close(w, ref)
        assert w[2, 0] < 1 and w[1, 0] == 4
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_artifact(compiler, monkeypatch, cuda_device):
    def reject(recipe):
        raise UnsupportedRecipe("invalid_artifact", "rejected embedding")

    monkeypatch.setattr(compiler, "compile", reject)
    backend = RelocBackend(compiler=compiler)
    try:
        w, ids = torch.randn(6, 4), torch.tensor([[0, 1], [4, 1]])
        gm = torch.fx.symbolic_trace(case)
        run = backend(gm, (w, ids))
        assert run.rewritten is gm
        torch.testing.assert_close(run(w, ids), case(w, ids), check_stride=True)
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
        assert backend.stats()["folded_executions"] == 0
    finally:
        backend.close()
