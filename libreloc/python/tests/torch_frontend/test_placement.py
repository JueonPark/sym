"""Qualified choices, profile compatibility and real stream/precision semantics."""
from types import SimpleNamespace

import pytest
import torch
import pyreloc

from reloc_torch import PlacementPolicy, PlacementProfile, RelocBackend
from reloc_torch import placement
from reloc_torch.recipe import Cast, Recipe, Reshape, TensorSpec, Transpose
from reloc_torch.symbolic import Const, Symbol, dense_strides

CONTEXT = dict(cpu_load='idle', gpu_load='idle', overlap='none')


def recipe(typed=False, direction='h2d'):
    a, b = Symbol('s0'), Symbol('s1')
    source = TensorSpec((a,b), dense_strides((a,b)), Const(0), 'float32')
    destination = TensorSpec((b,a), dense_strides((b,a)), Const(0), 'float16' if typed else 'float32')
    ops = (Transpose((1,0)),) + ((Cast('float16','ieee_rne'),) if typed else ())
    return Recipe(source, ops, destination, direction)


class Runtime:
    epoch = 0
    def _require_open(self):
        pass
    def placement_capacity(self, typed):
        return ()
    def placement_configuration(self):
        return {}, self.epoch, True


def observations(r, path, costs=(1.,2.), context=CONTEXT):
    return [dict(family=placement.family(r), shape=[n,8], strides=[8,1], path=path,
                 wire_bytes=placement.wire_bytes(r,(n,8),path), resource_state=state,
                 completed_ms=cost, context=context)
            for state in ('cold','warm') for n,cost in zip((8,32),costs)]


def test_interpolation_compatibility_and_conservative_misses(monkeypatch, tmp_path):
    monkeypatch.setattr(placement, 'hardware', lambda d: {'gpu':'test'})
    r = recipe()
    rows = observations(r,'native',(2.,3.)) + observations(r,'torch_gpu',(.2,.3))
    profile = PlacementProfile(hardware={'gpu':'test'},execution={},observations=rows)
    path = tmp_path/'profile.json'
    profile.save(path)
    policy = PlacementPolicy(PlacementProfile.load(path),context=CONTEXT)
    runtime = Runtime()
    def choose(n):
        return policy.choose(SimpleNamespace(recipe=r),torch.zeros(n,8),torch.device('cuda:0'),runtime)
    decision = choose(16)
    assert decision[0] == 'torch_gpu'
    assert .2 < decision[2]['predicted_ms']['torch_gpu'] < .3
    policy.succeeded(decision,runtime)
    assert choose(16)[2]['resource_state'] == 'warm'
    runtime.epoch += 1
    assert choose(16)[2]['resource_state'] == 'cold'
    assert choose(64)[0] == 'native'
    assert policy.stats()['last']['reason'] == 'profile_missing_native_coverage'
    monkeypatch.setattr(placement,'hardware',lambda d:{'gpu':'other'})
    assert choose(16)[2]['reason'] == 'profile_hardware_mismatch'


def test_context_options_state_and_wire_do_not_cross_profiles(monkeypatch):
    monkeypatch.setattr(placement,'hardware',lambda d:{})
    r, runtime = recipe(True), Runtime()
    rows = observations(r,'torch_cpu',(2.,3.)) + observations(r,'torch_gpu',(.2,.3))
    context = dict(CONTEXT)
    policy = PlacementPolicy(PlacementProfile(hardware={},execution={},observations=rows),context=lambda:context)
    choose = lambda:policy.choose(SimpleNamespace(recipe=r),torch.zeros(16,8),torch.device('cuda:0'),runtime)
    assert choose()[0] == 'torch_gpu'
    context['gpu_load'] = 'busy'
    assert choose()[0] == 'torch_cpu'
    assert choose()[2]['reason'] == 'profile_missing_native_coverage'
    context['gpu_load'] = 'idle'
    runtime.placement_configuration = lambda:({'pinning':'pageable'},0,True)
    assert choose()[2]['reason'] == 'profile_execution_mismatch'
    # A profile for half-width wire must not rank an FP32-upload GPU path.
    bad = observations(r,'torch_gpu')
    for row in bad:
        row['wire_bytes'] //= 2
    profile = PlacementProfile(hardware={},execution={},observations=bad)
    assert profile.predict(placement.family(r),(16,8),'torch_gpu','cold',CONTEXT,512) is None


def test_validation_forced_scope_and_bounded_warm_tracking():
    with pytest.raises(ValueError,match='format'):
        PlacementProfile.from_dict({'format':'pinning/1'})
    r, runtime = recipe(), Runtime()
    rows = observations(r,'native')
    rows[0]['completed_ms'] = float('nan')
    with pytest.raises(ValueError,match='invalid'):
        PlacementProfile(hardware={},execution={},observations=rows)
    policy = PlacementPolicy(capacity=2)
    for n in (8,16,32):
        decision = policy.choose(SimpleNamespace(recipe=r),torch.zeros(n,8),torch.device('cuda:0'),runtime)
        assert decision[0] == 'native' and decision[2]['reason'] == 'no_profile'
        policy.succeeded(decision,runtime)
    assert policy.stats()['cached_paths'] == 2
    with pytest.raises(ValueError,match='not qualified'), policy.force('native'):
        policy.choose(SimpleNamespace(recipe=recipe(True)),torch.zeros(8,8),torch.device('cuda:0'),runtime)


def test_discovery_failure_is_conservative(monkeypatch):
    def unavailable(device):
        raise OSError('driver inventory unavailable')
    monkeypatch.setattr(placement,'hardware',unavailable)
    r = recipe()
    policy = PlacementPolicy(PlacementProfile(hardware={},execution={},
        observations=observations(r,'native')),context=CONTEXT)
    decision = policy.choose(SimpleNamespace(recipe=r),torch.zeros(16,8),torch.device('cuda:0'),Runtime())
    assert decision[0] == 'native'
    assert decision[2]['reason'] == 'profile_hardware_unavailable'


def test_unqualified_recipe_keeps_existing_runtime():
    r = recipe()
    r = Recipe(r.source, (Reshape(r.source.shape),)+r.operations,r.destination,r.direction)
    policy = PlacementPolicy()
    args = (SimpleNamespace(recipe=r),torch.zeros(16,8),torch.device('cuda:0'),Runtime())
    assert policy.choose(*args) is None
    assert policy.stats()['choices'] == {'legacy:unsupported_recipe':1}
    with policy.force('torch_gpu'),pytest.raises(ValueError,match='not qualified'):
        policy.choose(*args)


def test_d2h_warm_history_is_specific_to_source_device():
    policy, runtime = PlacementPolicy(), Runtime()
    spec = SimpleNamespace(recipe=recipe(direction='d2h'))
    def choose(index):
        source = SimpleNamespace(shape=(16,8),stride=lambda:(8,1),device=torch.device('cuda',index))
        return policy.choose(spec,source,torch.device('cpu'),runtime)
    policy.succeeded(choose(0),runtime)
    assert choose(0)[2]['resource_state'] == 'warm'
    assert choose(1)[2]['resource_state'] == 'cold'


@pytest.mark.gpu
def test_selected_execution_failure_never_retries(cuda_device,monkeypatch):
    from reloc_torch.runtime import ExecutionError
    policy = PlacementPolicy()
    backend = RelocBackend(placement=policy)
    compiled = torch.compile(lambda x:x.t().contiguous().to(cuda_device),backend=backend,fullgraph=True)
    attempts=[]
    def fail(*args):
        attempts.append(args[-1])
        raise RuntimeError('injected launch failure')
    try:
        with torch.no_grad():
            compiled(torch.ones(8,16))
            monkeypatch.setattr(placement,'replay',fail)
            with policy.force('torch_gpu'),pytest.raises(ExecutionError,match='injected launch failure'):
                compiled(torch.ones(8,16))
        assert attempts == ['torch_gpu']
        assert not backend.stats()['fallbacks']
        assert backend.stats()['runtime_executions'] == 0
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('direction',['h2d','d2h'])
@pytest.mark.parametrize('typed',[False,True])
def test_forced_paths_current_stream_shape_and_rounding(cuda_device,direction,typed):
    if not pyreloc.cuda_enabled:
        pytest.skip('CUDA runtime unavailable')
    def fn(x):
        value = x.t().contiguous()
        if typed:
            value = value.to(dtype=torch.float16)
        return value.to(cuda_device if direction == 'h2d' else 'cpu')
    policy = PlacementPolicy(context=CONTEXT)
    backend = RelocBackend(placement=policy)
    compiled = torch.compile(fn,backend=backend,fullgraph=True,dynamic=True)
    stream = torch.cuda.Stream(device=cuda_device)
    paths = ['torch_cpu','torch_gpu','sym_cpu'] + (['sym_gpu'] if typed else ['native'])
    try:
        with torch.no_grad(),torch.cuda.stream(stream):
            for n in (11,19):
                values = torch.randn(n,8)
                values[0,:] = torch.tensor([0.,-0.,2**-24,2**-25,65504.,65520.,float('inf'),float('nan')])
                x = values.to(cuda_device) if direction == 'd2h' else values
                expected = fn(x)
                saved = []
                for path in paths:
                    with policy.force(path):
                        out = compiled(x)
                    assert policy.stats()['last']['path'] == path
                    assert out.shape == expected.shape and out.stride() == expected.stride()
                    a,b = out.cpu(),expected.cpu()
                    assert torch.equal(torch.isnan(a),torch.isnan(b))
                    good = ~torch.isnan(b)
                    dtype = torch.int16 if typed else torch.int32
                    assert torch.equal(a.view(dtype)[good],b.view(dtype)[good])
                    saved.append((out,out.clone()))
                for out,copy in saved:
                    torch.testing.assert_close(out,copy,rtol=0,atol=0,equal_nan=True)
            stream.synchronize()
        assert not backend.stats()['fallbacks']
        assert backend.stats()['plan_compiles'] == 1
    finally:
        backend.close()


@pytest.mark.gpu
def test_automatic_profile_uses_live_values_and_composes_with_inductor(cuda_device,monkeypatch):
    if not pyreloc.cuda_enabled:
        pytest.skip('CUDA runtime unavailable')
    policy = PlacementPolicy(context=CONTEXT)
    backend = RelocBackend(placement=policy,compute_backend='inductor')
    fn = lambda x: (x.t().contiguous().to(cuda_device) + 1).sin()
    compiled = torch.compile(fn,backend=backend,fullgraph=True,dynamic=True)
    try:
        with torch.no_grad():
            x = torch.randn(16,8)
            torch.testing.assert_close(compiled(x),fn(x))
            assert policy.stats()['last']['path'] == 'native'
            monkeypatch.setattr(placement,'hardware',lambda d:{})
            execution,_,_ = backend.runtime.placement_configuration()
            policy.profile = PlacementProfile(hardware={},execution=execution,
                observations=observations(recipe(),'native',(2.,3.)) +
                             observations(recipe(),'torch_gpu',(.2,.3)))
            x.numpy()[:] *= 2
            torch.testing.assert_close(compiled(x),fn(x))
            assert policy.stats()['last']['path'] == 'torch_gpu'
        assert backend.stats()['inductor_compiles'] == 1
        assert backend.stats()['runtime_executions'] == 0
        assert not backend.stats()['fallbacks']
        backend.close()
        with torch.no_grad(),pytest.raises(RuntimeError,match='closed'):
            compiled(x)
    finally:
        backend.close()


def bounded(r, path, lo, mid, hi, *, state='cold', n=8):
    row = next(row for row in observations(r, path)
               if row['resource_state'] == state and row['shape'][0] == n)
    return dict(row, lower_ms=lo/1000, completed_ms=mid/1000, upper_ms=hi/1000,
                implementation_id=f'placement.v1/{r.direction}/{path}', evidence_id=path+'-'+state)


def test_shared_placement_uses_exact_intervals_and_conservative_reference(monkeypatch):
    monkeypatch.setattr(placement, 'hardware', lambda *a, **kw: {'gpu': 'here'})
    r, runtime = recipe(), Runtime()
    cpu = bounded(r, 'native', 100, 110, 120)
    gpu = bounded(r, 'torch_gpu', 60, 70, 80)

    def profile(*rows):
        return PlacementProfile(hardware={'gpu': 'here'}, execution={}, observations=rows)

    policy = PlacementPolicy(profile(cpu, gpu), evaluator='shared', context=CONTEXT)

    def choose(n=8):
        return policy.choose(SimpleNamespace(recipe=r), torch.zeros(n, 8), 'cuda:0', runtime)

    path, _, record = choose()
    assert path == 'torch_gpu' and record['reason'] == 'profitable'
    assert record['implementation_id'] == 'placement.v1/h2d/torch_gpu'
    assert record['cost_decision']['comparison']['saving_lower_us'] == pytest.approx(20)
    assert record['predicted_ms'] == {'native': .11, 'torch_gpu': .07}
    assert choose()[2]['cache_hit']
    policy.profile = profile(cpu, dict(gpu, upper_ms=.09))
    assert choose()[0] == 'native' and choose()[2]['reason'] == 'insufficient_gain'
    policy.profile = profile(cpu, gpu, bounded(r, 'native', 200, 210, 220, n=32),
                             bounded(r, 'torch_gpu', 60, 70, 80, n=32))
    assert choose(16)[2]['reason'] == 'baseline_cost_unknown'
    for bad in (dict(gpu, wire_bytes=128), dict(gpu, implementation_id='old'),
                dict(gpu, resource_state='warm'), observations(r, 'torch_gpu')[0]):
        policy.profile = profile(cpu, bad)
        assert choose()[2]['reason'] == 'no_priced_candidate'
    policy.profile = profile(cpu, gpu, gpu)
    decision = choose()[2]['cost_decision']
    assert decision['reason'] == 'no_priced_candidate'
    assert any(row['estimate'] == {'status': 'unknown', 'reason': 'ambiguous_evidence'}
               for row in decision['rows'])
    policy.profile = profile(gpu)
    assert choose()[2]['reason'] == 'baseline_cost_unknown'
    with policy.force('torch_cpu'):
        assert choose()[2]['reason'] == 'forced'


def test_shared_warmth_does_not_cross_owner_clear_during_execution(monkeypatch):
    monkeypatch.setattr(placement, 'hardware', lambda *a, **kw: {})
    r, runtime = recipe(), Runtime()
    policy = PlacementPolicy(evaluator='shared')
    args = SimpleNamespace(recipe=r), torch.zeros(8, 8), 'cuda:0', runtime
    cold = policy.choose(*args)
    runtime.epoch += 1
    policy.succeeded(cold, runtime)
    fresh = policy.choose(*args)
    assert fresh[2]['resource_state'] == 'cold'
    policy.succeeded(fresh, runtime)
    assert policy.choose(*args)[2]['resource_state'] == 'warm'


@pytest.mark.gpu
@pytest.mark.parametrize('direction', ['h2d', 'd2h'])
def test_shared_placement_routes_one_typed_id_and_tracks_capacity(cuda_device, direction, monkeypatch):
    from reloc_torch import TransferResources, dispatch
    monkeypatch.setattr(placement, 'hardware', lambda *a, **kw: {'gpu': 'here'})
    policy = PlacementPolicy(evaluator='shared', context=CONTEXT)
    resources = TransferResources()
    backend = RelocBackend(placement=policy, transfer_resources=resources,
                           transfer_options={'pinning': 'pageable'})
    target = cuda_device if direction == 'h2d' else 'cpu'
    fn = lambda x: x.t().contiguous().half().to(target)
    run = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
    label = 'cuda_relocate_f32' if direction == 'h2d' else 'cuda_stages_then_cpu@1'
    expected_id = f'typed.v1/{direction}/{label}'
    r = recipe(True, direction)
    rows = [bounded(r, 'torch_cpu', 100, 110, 120, state=s, n=32) for s in ('cold', 'warm')]
    rows += [dict(bounded(r, 'sym_gpu', 50, 60, 70, state=s, n=32),
                  implementation_id=expected_id) for s in ('cold', 'warm')]
    original = dispatch.prepare_typed_transfer
    routed = []

    def capture(*args, **kwargs):
        routed.append(kwargs['implementation'])
        return original(*args, **kwargs)

    monkeypatch.setattr(dispatch, 'prepare_typed_transfer', capture)
    try:
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream(device=cuda_device)):
            x = torch.randn(32, 8, device='cpu' if direction == 'h2d' else cuda_device)
            torch.testing.assert_close(run(x), fn(x))
            execution = backend.runtime.placement_configuration()[0]
            policy.profile = PlacementProfile(hardware={'gpu': 'here'}, execution=execution,
                                              observations=rows)
            for state in ('cold', 'warm', 'warm'):
                torch.testing.assert_close(run(x), fn(x))
                last = policy.stats()['last']
                assert last['implementation_id'] == expected_id
                assert last['resource_state'] == state
                assert last['reason'] == 'profitable'
                selected = next(row for row in last['cost_decision']['rows'] if row['id'] == expected_id)
                assert selected['device_bytes'] == (2048 if direction == 'h2d' else 512)
            assert last['cache_hit']
            assert routed == [expected_id]*3
            assert backend.stats()['dispatches'] == {label: 3}
            large = torch.randn(4096, 8, device=x.device)
            with policy.force('sym_gpu'):
                torch.testing.assert_close(run(large), fn(large))
            assert policy.stats()['last']['resource_state'] == 'cold'
            torch.testing.assert_close(run(x), fn(x))
            assert policy.stats()['last']['resource_state'] == 'cold'
            resources.clear()
            torch.testing.assert_close(run(x), fn(x))
            assert policy.stats()['last']['resource_state'] == 'cold'
            assert not backend.stats()['fallbacks']
    finally:
        backend.close()
        resources.close()


def test_shared_profile_guards_pin_settings_load_and_measured_target(monkeypatch):
    machine, context, runtime, r = {'gpu': 'A'}, dict(CONTEXT), Runtime(), recipe()
    monkeypatch.setattr(placement, 'hardware', lambda *a, **kw: dict(machine))
    execution = {'pinning': 'pageable'}
    runtime.placement_configuration = lambda: (dict(execution), 0, False)
    profile = PlacementProfile(hardware=machine, execution=execution, observations=[
        bounded(r, 'native', 100, 110, 120), bounded(r, 'torch_cpu', 60, 70, 80)])
    policy = PlacementPolicy(profile, context=lambda: context, evaluator='shared')

    def choose():
        return policy.choose(SimpleNamespace(recipe=r), torch.zeros(8, 8), 'cuda:0', runtime)[2]

    assert choose()['path'] == 'torch_cpu'
    context['gpu_load'] = 'busy'
    assert choose()['reason'] == 'baseline_cost_unknown'
    context['gpu_load'] = 'idle'
    execution['pinning'] = 'pinned'
    assert choose()['reason'] == 'profile_execution_mismatch'
    execution['pinning'] = 'pageable'
    machine['gpu'] = 'B'
    assert choose()['reason'] == 'profile_hardware_mismatch'
    # Retagging a public metadata dictionary must not authorize a stale cached result.
    profile.hardware.update(machine)
    assert choose()['reason'] == 'profile_hardware_mismatch'


@pytest.mark.gpu
def test_shared_placement_rejects_known_typed_scratch_overflow_before_launch(cuda_device, compiler):
    from reloc_torch import TransferResources
    from reloc_torch.runtime import TransportAdapter
    compiled = compiler.compile(recipe(True))
    with TransferResources(max_typed_live_bytes=512) as resources:
        runtime = TransportAdapter(transfer_resources=resources)
        policy = PlacementPolicy(evaluator='shared')
        with pytest.raises(ValueError, match='not qualified'), policy.force('sym_gpu'):
            policy.choose(compiled, torch.zeros(32, 8), cuda_device, runtime)
        assert resources.stats()['typed']['requests'] == 0
        assert runtime.placement_configuration()[0]['resource_limits']['max_typed_live_bytes'] == 512


@pytest.mark.gpu
def test_shared_single_slot_replacement_invalidates_warm_path(cuda_device):
    from reloc_torch import TransferResources

    policy = PlacementPolicy(evaluator='shared')
    with TransferResources(max_typed_contexts=1) as resources:
        backend = RelocBackend(placement=policy, transfer_resources=resources,
                               transfer_options={'pinning': 'pageable', 'gather_threads': 8})
        fn = lambda x: x.t().contiguous().half().to(cuda_device)
        run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
        try:
            with torch.no_grad():
                x = torch.randn(512, 256)
                states = []
                for path in ('sym_cpu', 'sym_cpu', 'sym_gpu', 'sym_cpu'):
                    with policy.force(path):
                        torch.testing.assert_close(run(x), fn(x))
                    states.append(policy.stats()['last']['resource_state'])
                assert resources.stats()['typed']['evictions'] > 0
                assert states == ['cold', 'warm', 'cold', 'cold']
        finally:
            backend.close()
