"""Integer and boolean storage is byte-preserving through the layout path."""
import hashlib

import pytest
import torch

import pyreloc
from pyreloc.torch_interop import as_ptr
from reloc_torch import RelocBackend
from reloc_torch.artifact import CompiledRecipe, _admit
from reloc_torch.backend import identity_recipe
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.symbolic import GuardError

TYPES = (torch.int32, torch.int64, torch.uint8, torch.bool)


def data(dtype):
    if dtype == torch.bool:
        return torch.tensor([[True, False, True], [True, True, False]])
    info = torch.iinfo(dtype)
    return torch.tensor([[info.min, info.max, 0], [128, 1, 42]], dtype=dtype)


def upload(x):
    return x.t().contiguous().cuda()


def download(x):
    return x.t().contiguous().cpu()


def candidate(x, fn=upload):
    report = import_graph(torch.fx.symbolic_trace(fn), (x,))
    assert not report.exclusions
    c, = report.candidates
    return c


@pytest.mark.parametrize('dtype', TYPES)
@pytest.mark.parametrize('identity', [False, True])
def test_exact_storage(compiler, dtype, identity):
    x = data(dtype)
    name = str(dtype).split('.')[-1]
    recipe = identity_recipe(2, name, 'h2d') if identity else candidate(x).recipe
    a = CompiledRecipe.from_bytes(compiler.compile(recipe).to_bytes())
    assert a.wire_version == 0 and not a.typed
    assert a.manifest['logical_source']['dtype'] == a.manifest['logical_destination']['dtype'] == name
    plan = pyreloc.load_plan(a.plan_bytes)
    assert plan.element_size == x.element_size()
    bound = pyreloc.bind(plan, a.bind_values(x))
    expected = x if identity else x.t().contiguous()
    out = torch.empty_like(expected)
    pyreloc.relocate(bound, *as_ptr(x), *as_ptr(out))
    assert out.numpy().tobytes() == expected.numpy().tobytes()
    assert bound.total_bytes == x.nbytes
    with pytest.raises(GuardError):
        a.bind_values(x.view({torch.int32: torch.float32, torch.int64: torch.float64,
                              torch.uint8: torch.bool, torch.bool: torch.uint8}[dtype]))


@pytest.mark.parametrize('dtype', TYPES)
def test_direct_copy_and_value_changes_stay_native(dtype):
    x = data(dtype)
    for fn, reason in [
        (lambda x: x.cuda(), 'native_dense_copy'),
        (lambda x: x.reshape(3, 2).cuda(), 'native_dense_copy'),
        (lambda x: x.float().cuda(), 'typed_transform_unavailable'),
        (lambda x: torch.nn.functional.pad(x, (1, 1)).cuda(), 'storage_transform_unsupported'),
        (lambda x: x.t().cuda(), 'destination_layout'),
    ]:
        report = import_graph(torch.fx.symbolic_trace(fn), (x,))
        assert not report.candidates
        assert reason in {e.reason for e in report.exclusions}


def test_storage_contract_cannot_be_retagged(compiler):
    byte = compiler.compile(candidate(data(torch.uint8)).recipe)
    boolean = compiler.compile(candidate(data(torch.bool)).recipe)
    assert byte.plan_bytes == boolean.plan_bytes
    assert byte.manifest['input_sha256'] != boolean.manifest['input_sha256']
    with pytest.raises(RuntimeError, match='descriptor mismatch'):
        _admit(byte.recipe, emit_mlir(byte.recipe).encode(), byte.plan_bytes, boolean.manifest)
    wider = compiler.compile(candidate(data(torch.int64)).recipe).plan_bytes
    manifest = dict(byte.manifest, plan_sha256=hashlib.sha256(wider).hexdigest())
    with pytest.raises(RuntimeError, match='storage'):
        _admit(byte.recipe, emit_mlir(byte.recipe).encode(), wider, manifest)


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', TYPES)
@pytest.mark.parametrize('fn', [upload, download])
def test_fullgraph_layout(cuda_device, dtype, fn):
    backend = RelocBackend(compute_backend='inductor')
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = data(dtype)
            if fn is download:
                x = x.cuda()
            run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            for _ in range(2):
                out = run(x)
                torch.testing.assert_close(out, fn(x), check_stride=True, atol=0, rtol=0)
                out.zero_()
                x.bitwise_not_()
            stats = backend.stats()
            assert stats['plan_compiles'] == stats['replaced_regions'] == 1
            assert stats['folded_executions'] == stats['native_executions'] == 2
            assert not stats['fallbacks']
    finally:
        backend.close()


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_unaligned_storage_never_reaches_native(dtype):
    from reloc_torch.runtime import source_reason

    x = torch.frombuffer(bytearray(65), offset=1, dtype=dtype)
    assert x.data_ptr() % x.element_size()
    assert source_reason(x) == 'unaligned_storage'
    assert source_reason(data(dtype).t()) == 'unsupported_layout'
    assert source_reason(data(dtype).flatten()[1:]) == 'storage_offset'
    assert source_reason(torch._neg_view(data(dtype))) == 'unsupported_layout'


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_uploaded_ids_stop_before_resident_lookup(cuda_device, dtype):
    def lookup(ids, table):
        return torch.nn.functional.embedding(upload(ids), table)

    args = torch.tensor([[2, 0, 2], [1, 4, 0]], dtype=dtype), torch.randn(5, 8, device='cuda')
    gm = torch.fx.symbolic_trace(lookup)
    backend = RelocBackend()
    try:
        run = backend(gm, args)
        torch.testing.assert_close(run(*args), lookup(*args), rtol=0, atol=0, check_stride=True)
        assert backend.stats()['folded_executions'] == 1
        assert 'embedding' in run.rewritten.code
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('prepared', [True, False])
@pytest.mark.parametrize('dtype', TYPES)
def test_group_checks_current_storage(cuda_device, dtype, prepared):
    from reloc_torch.fast import FastTransfers

    x = data(dtype)
    with FastTransfers(prepared_groups=prepared) as owner:
        layout = owner.layout(candidate(x).recipe, x)
        torch.testing.assert_close(layout.execute(x, device_layout=False), upload(x), check_stride=True)
        other = x.view({torch.int32: torch.float32, torch.int64: torch.float64,
                        torch.uint8: torch.bool, torch.bool: torch.uint8}[dtype])
        with pytest.raises(ValueError):
            layout.execute(x, out=other.t().contiguous().cuda(), device_layout=False)


def test_same_width_float_plan_is_not_an_integer_plan(compiler):
    ids = compiler.compile(candidate(data(torch.int32)).recipe)
    floats = compiler.compile(candidate(data(torch.int32).float()).recipe)
    with pytest.raises(RuntimeError, match='storage'):
        _admit(ids.recipe, emit_mlir(ids.recipe).encode(), floats.plan_bytes,
               dict(ids.manifest, plan_sha256=floats.manifest['plan_sha256']))


@pytest.mark.parametrize('dtype,width', [('int32', 4), ('int64', 8), ('uint8', 1), ('bool', 1)])
def test_byte_overflow_and_rebinding(compiler, dtype, width):
    from types import SimpleNamespace

    a = compiler.compile(identity_recipe(1, dtype, 'd2h'))
    for n in (5, 17):
        bound = a.bind_layout(a.bind_values(torch.ones(n, dtype=getattr(torch, dtype))))
        assert bound.total_bytes == n * width
    with pytest.raises(GuardError, match='integer_overflow'):
        a.bind_values(SimpleNamespace(shape=((1 << 63) // width,), stride=(1,), dtype=dtype))


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', TYPES)
@pytest.mark.parametrize('direction', ['h2d', 'd2h'])
def test_direct_copy_policy_and_explicit_identity(compiler, cuda_device, dtype, direction):
    from reloc_torch.transport import prepare_transfer, execute_transfer

    x = data(dtype)
    if direction == 'd2h':
        x = x.cuda()
    device = 'cuda' if direction == 'h2d' else 'cpu'
    backend = RelocBackend()
    try:
        gm = torch.fx.symbolic_trace(lambda x: x.to(device))
        run = backend(gm, (x,))
        assert run.rewritten is gm
        expected = run(x)
        assert backend.stats()['exclusions'] == {'native_dense_copy': 1}
        assert backend.stats()['folded_executions'] == 0
        a = compiler.compile(identity_recipe(2, str(dtype).split('.')[-1], direction))
        actual = execute_transfer(prepare_transfer(a, x, device))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)
    finally:
        backend.close()


@pytest.mark.gpu
def test_rejected_plan_preserves_original(cuda_device, compiler, monkeypatch):
    from reloc_torch import UnsupportedRecipe

    def reject(recipe):
        raise UnsupportedRecipe('invalid_artifact', 'rejected storage plan')

    monkeypatch.setattr(compiler, 'compile', reject)
    backend = RelocBackend(compiler=compiler)
    try:
        x = data(torch.int64)
        gm = torch.fx.symbolic_trace(upload)
        run = backend(gm, (x,))
        assert run.rewritten is gm
        torch.testing.assert_close(run(x), upload(x), check_stride=True)
        assert backend.stats()['fold_failures'] == {'invalid_artifact': 1}
        assert backend.stats()['folded_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('prepared', [True, False])
def test_layout_group_revalidates_alignment(cuda_device, prepared):
    from reloc_torch.fast import FastTransfers

    x = data(torch.int64)
    bad = torch.frombuffer(bytearray(49), offset=1, dtype=x.dtype).reshape_as(x)
    with FastTransfers(prepared_groups=prepared) as owner:
        layout = owner.layout(candidate(x).recipe, x)
        layout.execute(x, device_layout=False)
        with pytest.raises(ValueError, match='align'):
            layout.execute(bad, device_layout=False)


@pytest.mark.parametrize('dtype', TYPES)
def test_reshape_transpose_preserves_bytes(compiler, dtype):
    x = data(dtype).flatten()

    def fn(x):
        return x.reshape(2, 3).t().contiguous().cuda()

    a = compiler.compile(candidate(x, fn).recipe)
    bound = a.bind_layout(a.bind_values(x))
    out = torch.empty((3, 2), dtype=dtype)
    pyreloc.relocate(bound, *as_ptr(x), *as_ptr(out))
    assert torch.equal(out, x.reshape(2, 3).t())


def test_byte_storage_cannot_enable_signed_padding(compiler):
    from reloc_torch import UnsupportedRecipe

    mlir = b'''func.func @pad(%x: !sym.tensor<[2], i8>) -> !sym.tensor<[4], i8> attributes {
      reloc.storage_dtype = "uint8"} {
      %0 = reloc.pad %x axis 0 lo 1 hi 1 value (1 : i8) : !sym.tensor<[2], i8> -> !sym.tensor<[4], i8>
      return %0 : !sym.tensor<[4], i8>
    }'''
    with pytest.raises(UnsupportedRecipe) as exc:
        compiler._export(mlir, ['--typed'])
    assert exc.value.reason == 'storage_transform_unsupported'


@pytest.mark.parametrize('dtype', TYPES)
def test_storage_does_not_expand_indexed_support(dtype):
    gm = torch.fx.symbolic_trace(lambda x, ids: x.index_select(0, ids).cuda())
    report = import_graph(gm, (data(dtype), torch.tensor([1, 0])))
    assert not report.candidates
    assert 'storage_transform_unsupported' in {e.reason for e in report.exclusions}
