"""Snapshot binding, queue admission and slot retirement."""
from concurrent.futures import ThreadPoolExecutor

import pyreloc
import pytest
import torch

from reloc_torch import PreparedWireWeights
from test_wire_weights import expected, inputs

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('fallback', [True, False])
def test_revision_lifetime(compiler, cuda_device, monkeypatch, fallback):
    from reloc_torch import fast
    if fallback:
        monkeypatch.setattr(fast, '_load_native_views', lambda: None)
    q, s = inputs()
    with PreparedWireWeights(cuda_device, compiler=compiler, max_entries=2) as w:
        v1 = w.prepare('a', q, s)
        with w.prepare_group(['a', 'a']) as g:
            assert g.revisions == (v1['revision'],) * 2
            pending = g.submit()
            w.prepare('a', q, s * 2)
            with pytest.raises(BufferError):
                w.prepare('a', q, s * 3)
            assert torch.equal(w.load('a').cpu(), expected(q, s * 2))
            w.invalidate()
            assert w.stats()['live_snapshots'] == 1
            with g.submit() as another:
                assert torch.equal(another.wait().tensors[1].cpu(), expected(q, s))
        with pytest.raises(RuntimeError, match='closed'):
            g.submit()
        assert w.stats()['prepared_bytes'] == v1['prepared_bytes']
        assert torch.equal(pending.wait().tensors[0].cpu(), expected(q, s))
        pending.close()
        assert w.stats()['prepared_bytes'] == 0


def test_prefetch_resolves_at_submission(compiler, cuda_device):
    q, s = inputs()
    with PreparedWireWeights(cuda_device, compiler=compiler, max_in_flight=1,
                             max_prepared_groups=2) as w:
        for name in 'ab':
            w.prepare(name, q, s)
            w.load(name)
        with w.prefetch([['a'], ['a']]) as batches:
            (first,) = next(batches)
            cached = w.stats()['cached_groups']
            with pytest.raises(pyreloc.BindError):
                w.prepare('a', q, -s)
            assert w.stats()['cached_groups'] == cached
            w.prepare('a', q, s * 2)
            assert w.stats()['cached_groups'] == cached // 2
            (second,) = next(batches)
        assert torch.equal(first.cpu(), expected(q, s))
        assert torch.equal(second.cpu(), expected(q, s * 2))
        w.load_many(['b', 'a'])
        assert w.stats()['cached_groups'] <= 2
        w.invalidate()
        assert w.stats()['live_snapshots'] == 0


def test_concurrent_slots(compiler, cuda_device, monkeypatch):
    import reloc_torch.dispatch as dispatch
    q, s = inputs()
    with PreparedWireWeights(cuda_device, compiler=compiler, max_output_bytes=q.numel()*8) as w:
        w.prepare('a', q, s)
        with pytest.raises(BufferError):
            w.prepare_group(['a']*3)
        with pytest.raises(KeyError):
            w.prepare_group(['a', 'missing'])
        g = w.prepare_group(['a'])
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda _: g.submit(), range(2))
        with pytest.raises(BufferError):
            g.submit()
        old = a.wait()
        with pytest.raises(TypeError):
            old.report['items'] = []
        with pytest.raises(TypeError):
            old.report['items'][0]['executed'] = False
        saved = repr(old.report)
        stream = torch.cuda.Stream(device=cuda_device)
        with torch.cuda.stream(stream):
            copy = b.wait_stream()[0].clone()
        a.close()
        b.close()
        assert torch.equal(copy.cpu(), expected(q, s))
        if g.native:
            def forbidden(*args, **kwargs):
                pytest.fail('reconstructed invariant requests or scanned parameters')
            monkeypatch.setattr(dispatch, 'PreparedTypedTransfer', forbidden)
            monkeypatch.setattr(dispatch, '_parameter_snapshot', forbidden)
        with g.submit() as c, g.submit() as d:
            new = c.wait()
            assert repr(old.report) == saved and old.report is not new.report
            assert old.tensors[0].data_ptr() != new.tensors[0].data_ptr()
            assert d.wait().tensors[0].data_ptr() != new.tensors[0].data_ptr()
        if g.native:
            stats = g.stats()
            assert (stats['group_constructions'], stats['view_descriptors'], stats['rebinds']) == (2, 4, 2)
        with monkeypatch.context() as patch:
            patch.setattr(w, '_pid', -1)
            for op in [g.submit, g.close, g.stats]:
                with pytest.raises(RuntimeError, match='process'):
                    op()
        held = g.submit()
    with pytest.raises(RuntimeError, match='closed'):
        held.wait()
    with pytest.raises(RuntimeError, match='closed'):
        g.submit()
    assert w.stats()['live_snapshots'] == 0


def test_scratch_failure(compiler, cuda_device):
    with PreparedWireWeights(cuda_device, compiler=compiler, max_scratch_bytes=1) as w:
        w.prepare('a', *inputs())
        with w.prepare_group(['a']) as g:
            with pytest.raises(RuntimeError, match='scratch|budget|resource'):
                g.submit()
            assert w.stats()['queue']['held'] == 0


def test_direct_and_bound_share_admission(compiler, cuda_device):
    q, s = inputs()
    with PreparedWireWeights(cuda_device, compiler=compiler, max_prepared_groups=0,
                             max_in_flight=1) as w:
        w.prepare('w', q, s)
        with w.prepare_group(['w']) as g:
            with w.submit(['w']):
                with pytest.raises(BufferError):
                    g.submit()
            with g.submit():
                with pytest.raises(BufferError):
                    w.submit(['w'])
        assert w.stats()['cached_groups'] == 0
        assert w.stats()['queue']['totals']['groups'] == 2


def test_fast_cache_does_not_pin_retired_sources(compiler, cuda_device):
    from reloc_torch.fast import FastWeights, FastTransfers
    with PreparedWireWeights(cuda_device, compiler=compiler) as w, FastTransfers(
            cuda_device, compiler=compiler) as fast:
        w.prepare('a', *inputs())
        loader = FastWeights(fast, w)
        loader.submit(['a']).wait()
        w.invalidate('a')
        assert w.stats()['live_snapshots'] == 0
