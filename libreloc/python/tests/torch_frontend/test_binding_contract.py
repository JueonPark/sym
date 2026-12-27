"""Cross-input provenance, checked storage spans and verified function IR."""
from dataclasses import replace
import json
import os
import subprocess

import pytest

from reloc_torch.mlir_emit import emit_contract, emit_mlir
from reloc_torch.recipe import BindingContract, IndexSelect, Recipe, ShapeGuard, TensorSpec
from reloc_torch.symbolic import (Add, Const, DimensionSource, FloorDiv, GuardError,
                                  Mod, Mul, Symbol, UnsupportedSymbolicExpr, bind_contract)


N, K = Symbol('N'), Symbol('K')


def example():
    return BindingContract(
        (TensorSpec((N, 4), (K, 1), 2, 'float32'),
         TensorSpec((N, K), (0, 1), 0, 'float16')),
        (TensorSpec((4, N), (1, 5), 1, 'float32'),
         TensorSpec((FloorDiv(N, 2), K), (K, 1), 0, 'float16')),
        (ShapeGuard('le', 4, K), ShapeGuard('eq', Mod(N, 2), 0),
         ShapeGuard('lt', N, Add(K, Const(4)))))


def concrete(n=4, k=6):
    return (TensorSpec((n, 4), (k, 1), 2, 'float32'),
            TensorSpec((n, k), (0, 1), 0, 'float16'))


def test_provenance_rebind_and_physical_storage():
    contract = example()
    assert contract.sources == (DimensionSource('N', 0, 0), DimensionSource('N', 1, 0),
                                DimensionSource('K', 1, 1))
    for n, k in ((4, 6), (8, 9)):
        sizes = ((2 + (n - 1) * k + 4) * 4, k * 2)
        bound = bind_contract(contract, concrete(n, k), sizes)
        assert bound.inputs == concrete(n, k)
        assert bound.bindings == {'N': n, 'K': k}
        assert bound.input_bytes == sizes
        assert bound.output_bytes == (5 * n * 4, n * k)
        assert bound.outputs == (TensorSpec((4, n), (1, 5), 1, 'float32'),
                                 TensorSpec((n // 2, k), (k, 1), 0, 'float16'))
        for axis in range(2):
            too_small = list(sizes)
            too_small[axis] -= 1
            with pytest.raises(GuardError, match='storage_bounds'):
                bind_contract(contract, concrete(n, k), too_small)


@pytest.mark.parametrize('n,k', [(3, 6), (2, 3), (10, 6)])
def test_required_guards(n, k):
    with pytest.raises(GuardError, match='shape_guard'):
        bind_contract(example(), concrete(n, k), (1024, 1024))


@pytest.mark.parametrize('change,reason', [
    (dict(shape=(5, 6)), 'repeated_symbol'),
    (dict(offset=1), 'input_descriptor'),
    (dict(dtype='float32'), 'input_descriptor'),
    (dict(strides=(1, 1)), 'input_descriptor'),
    (dict(shape=(4,)), 'input_descriptor'),
    (dict(offset=2**63), 'integer_overflow'),
])
def test_descriptor_mismatch(change, reason):
    x, y = concrete()
    with pytest.raises(GuardError, match=reason):
        bind_contract(example(), (x, replace(y, **change)), (96, 12))


@pytest.mark.parametrize('change,reason', [
    (dict(strides=(1, 0)), 'output_overlap_unproven'),
    (dict(strides=(2, 4)), 'output_overlap_unproven'),
    (dict(strides=(-1, 5)), 'negative_layout'),
    (dict(offset=-1), 'negative_layout'),
    (dict(offset=2**61), 'integer_overflow'),
    (dict(strides=(1, 2**62)), 'integer_overflow'),
    (dict(shape=(4, Mul(N, Const(2**61)))), 'integer_overflow'),
    (dict(shape=(4, Mod(N, 2))), 'positive_extent'),
])
def test_reject_unsafe_output(change, reason):
    contract = example()
    output = replace(contract.outputs[0], **change)
    with pytest.raises(GuardError, match=reason):
        bind_contract(replace(contract, outputs=(output,)), concrete(), (96, 12))


def test_missing_operand_or_witness():
    with pytest.raises(GuardError, match='input_arity'):
        bind_contract(example(), concrete()[:1], (96,))
    with pytest.raises(UnsupportedSymbolicExpr, match='no input extent binds symbol K'):
        replace(example(), inputs=example().inputs[:1])
    with pytest.raises(UnsupportedSymbolicExpr, match='no input extent binds symbol M'):
        replace(example(), guards=(ShapeGuard('eq', N, Symbol('M')),))
    with pytest.raises(ValueError, match='stride'):
        replace(example(), inputs=(TensorSpec((1, 2), (1,), 0, 'int8'),))


def test_multi_operand_contract_round_trip():
    ir = f"""func.func private @binding(!sym.tensor<[N, 4], f32>, !sym.tensor<[N, K], f16>)
        -> (!sym.tensor<[4, N], f32>, !sym.tensor<[N floordiv 2, K], f16>)
        attributes {{reloc.contract = {emit_contract(example())}}}
    """
    for _ in range(2):
        result = subprocess.run([os.environ['SYM_OPT']], input=ir, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        ir = result.stdout
    assert 'strides = [K, 1], offset = 2' in ir
    assert '#reloc.guard<eq, N mod 2, 0>' in ir
    assert '#reloc.guard<lt, N, K + 4>' in ir


def test_indexed_signature_and_fold():
    x = TensorSpec((N, 4), (4, 1), 0, 'float32')
    ids = TensorSpec((K,), (1,), 0, 'int64')
    dst = replace(x, shape=(K, 4))
    recipe = Recipe(x, (IndexSelect(ids),), dst, 'h2d')
    assert recipe.contract.inputs == (x, ids)
    result = subprocess.run([os.environ['SYM_OPT'], '--reloc-fold'],
                            input=emit_mlir(recipe), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '#reloc.contract<' in result.stdout
    assert 'reloc.indexed_plan_result' in result.stdout


@pytest.mark.parametrize('guarded', [True, False])
def test_legacy_export_cannot_discard_layout_or_guards(tmp_path, guarded):
    spec = TensorSpec((N,), (1,), 0, 'float32')
    recipe = Recipe(spec, (), spec, 'h2d')
    contract = (replace(recipe.contract, guards=(ShapeGuard('le', N, 64),))
                if guarded else replace(recipe.contract, inputs=(replace(spec, offset=1),)))
    ir = emit_mlir(recipe).replace(emit_contract(recipe.contract), emit_contract(contract))
    path, plan, manifest = (tmp_path / name for name in ('input.mlir', 'plan.bin', 'manifest.json'))
    path.write_text(ir)
    result = subprocess.run([os.environ['SYM_RELOC_EXPORT'], path, '--output', plan,
                             '--manifest', manifest], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert json.loads(manifest.read_text())['reason'] == 'binding_contract'
    assert not plan.exists()


@pytest.mark.parametrize('wire', [0, 1, 2])
def test_existing_portable_artifacts_reload(compiler, monkeypatch, wire):
    from reloc_torch import CompiledRecipe
    from reloc_torch import compiler as client
    from reloc_torch.recipe import Cast

    x = TensorSpec((N, Const(4)), (Const(4), Const(1)), Const(0), 'float32')
    ids = TensorSpec((K,), (Const(1),), Const(0), 'int64')
    recipes = (Recipe(x, (), x, 'h2d'),
               Recipe(x, (Cast('float16', 'ieee_rne'),), replace(x, dtype='float16'), 'h2d'),
               Recipe(x, (IndexSelect(ids),), replace(x, shape=(K, Const(4))), 'h2d'))
    recipe = recipes[wire]
    with monkeypatch.context() as legacy:
        legacy.setattr(client, 'emit_mlir', lambda r: emit_mlir(r, include_contract=False))
        old = compiler.compile(recipe)
    current = compiler.compile(recipe)
    assert old.manifest['input_sha256'] != current.manifest['input_sha256']
    assert CompiledRecipe.from_bytes(old.to_bytes()).plan_bytes == current.plan_bytes
    assert current.wire_version == wire
