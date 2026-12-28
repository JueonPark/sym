"""Admission is decided before the rewrite. Execution has no second selector."""
import dataclasses

import pyreloc
import pytest
import torch

from bench.issue401.calibrate import conversion, target
from bench.issue401.protocol import EXECUTION
from reloc_torch import D2HPolicy, RelocBackend
from reloc_torch.d2h_profile import D2HProfile, descriptors, digest
from reloc_torch.recipe import D2HByteRecipe


def profile(compiler, shape, scale, original, winner, machine):
    artifact = compiler.compile(D2HByteRecipe(shape, scale, original))
    rows = descriptors(artifact.program)
    for name, row in rows.items():
        cost = 15 if name == winner else 120
        row.update(cold=[cost]*7, warm=[cost]*7)
    fn = conversion(original, scale)
    case = dict(plan_hex=artifact.plan.hex(), graph=digest(torch.fx.symbolic_trace(fn).code),
                shape=list(shape), strides=list(torch.empty(shape, device="meta").stride()),
                scale=scale, original_cut=original, rows=rows)
    return D2HProfile.build(target=machine, execution=EXECUTION, cases=[case],
                            provenance={"rounds": list("abcdefg")})


def test_admission_is_explicit_and_mutually_exclusive():
    from reloc_torch import D2HAdmission, D2HShadow

    with pytest.raises(TypeError):
        RelocBackend(d2h_admission=True)
    with pytest.raises(ValueError):
        RelocBackend(d2h_admission=D2HAdmission(), d2h_shadow=D2HShadow())
    with pytest.raises(TypeError):
        D2HAdmission(profile="profile.json")
    assert "d2h_admission" not in RelocBackend().stats()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["missing", "stale", "unprofitable", "context"])
def test_keep_fx_has_no_handle_and_no_runtime_fallback(cuda_device, compiler, kind):
    from reloc_torch import D2HAdmission

    shape = (3, 32, 32)
    machine = target()
    if kind == "stale":
        machine["frontend_sha256"] = "old"
    winner = "intact_fx" if kind == "unprofitable" else "torch_stages.v1@0/pageable"
    p = None if kind == "missing" else profile(compiler, shape, 255, 0, winner, machine)
    context = "unknown" if kind == "context" else "isolated_inference"
    config = D2HAdmission(profile=p, context=context, state="warm")
    backend = RelocBackend(compute_backend="inductor", d2h_admission=config)
    fn = conversion(0, 255)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(shape, device=cuda_device, dtype=torch.float16)
            gm = torch.fx.symbolic_trace(fn)
            run = backend(gm, (x,))
            assert run.rewritten is gm and not run.handles
            assert torch.equal(run(x), fn(x))
        stats = backend.stats()
        assert stats["live_handles"] == stats["folded_executions"] == stats["replaced_regions"] == 0
        assert stats["inductor_executions"] == 1 and not stats["fallbacks"]
        reason = "insufficient_gain" if kind == "unprofitable" else "baseline_cost_unknown"
        assert stats["d2h_admission"]["declines"] == {reason: 1}
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [127, 255])
@pytest.mark.parametrize("original,winner", [(0, "triton_pack.v1@5/pageable"),
                                             (5, "torch_stages.v1@0/pageable"),
                                             (5, "torch_stages.v1@4/pinned")])
def test_selected_once_all_half_bits(cuda_device, compiler, monkeypatch, original, winner, scale):
    from reloc_torch import D2HAdmission

    shape = (256, 256)
    p = profile(compiler, shape, scale, original, winner, target())
    config = D2HAdmission(profile=p, context="isolated_inference", state="warm")
    fn = conversion(original, scale)
    backend = RelocBackend(compute_backend="inductor", d2h_admission=config,
                           d2h_policy=D2HPolicy(max_pinned_bytes=4*65536))
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.arange(65536, device=cuda_device, dtype=torch.int32).short().view(torch.float16)
            x = x.reshape(shape)
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            expected = fn(x)
            held = run(x)
            monkeypatch.setattr(pyreloc, "select", lambda *a, **kw: pytest.fail("second selection"))
            x.zero_()
            other = run(x)
            assert torch.equal(held, expected) and torch.equal(other, fn(x))
            assert held.stride() == expected.stride() and not held.is_pinned()
            assert held.data_ptr() != other.data_ptr()
        stats = backend.stats()
        assert stats["live_handles"] == stats["replaced_regions"] == 1
        assert not stats["fallbacks"] and stats["folded_executions"] == 2
        record, = stats["d2h_admission"]["decisions"]
        assert record["proposal"]["selected_id"] == record["observed"]["row_id"] == winner
        assert record["observed"]["executions"] == 2
    finally:
        backend.close()


@pytest.mark.gpu
def test_cache_hit_rechecks_provider_generation_and_stream(cuda_device, compiler, monkeypatch):
    from reloc_torch import D2HAdmission, TransferResources
    from reloc_torch import d2h

    fn = conversion(0, 127)
    gm = torch.fx.symbolic_trace(fn)
    shape = (3, 32, 32)
    p = profile(compiler, shape, 127, 0, "triton_pack.v1@5/pageable", target())
    config = D2HAdmission(profile=p, state="warm", context="isolated_inference")
    with TransferResources() as resources, torch.inference_mode():
        backend = RelocBackend(compute_backend="inductor", cache_capacity=1,
                               transfer_resources=resources, d2h_admission=config)
        try:
            x = torch.rand(shape, device=cuda_device, dtype=torch.float16)
            expected = fn(x)
            with torch.cuda.stream(torch.cuda.Stream()):
                first = backend(gm, (x,))
                with monkeypatch.context() as patch:
                    patch.setattr(pyreloc, "select", lambda *a, **kw: pytest.fail("rescored hit"))
                    patch.setattr(p, "lookup", lambda *a, **kw: pytest.fail("rebuilt costs on hit"))
                    second = backend(gm, (x,))
                assert torch.equal(first(x), expected) and torch.equal(second(x), expected)
                resources.clear()
                assert torch.equal(second(x), expected)
                third = backend(gm, (x,))
                assert torch.equal(third(x), expected)
                with monkeypatch.context() as patch:
                    patch.setattr(d2h, "triton_available", lambda: False)
                    assert torch.equal(third(x), expected)
                    missing = backend(gm, (x,))
                    assert missing.rewritten is gm and not missing.handles
            assert torch.equal(third(x), expected)
            stats = backend.stats()
            info = stats["d2h_admission"]
            assert info["lookups"] == {"hit": 1, "miss": 3}
            assert info["cache"] == {"entries": 1, "evictions": 2}
            assert len({r["decision_id"] for r in info["decisions"]}) == 4
            assert stats["fallbacks"] == {"d2h_resources": 1, "d2h_provider": 1, "d2h_context": 1}
            assert stats["folded_executions"] == 3
        finally:
            backend.close()


@pytest.mark.gpu
def test_force_controls_and_no_retry_after_provider_failure(cuda_device, monkeypatch):
    from reloc_torch import D2HAdmission, _rgb8

    fn = conversion(0, 127)
    gm = torch.fx.symbolic_trace(fn)
    x = torch.rand((3, 32, 32), device=cuda_device, dtype=torch.float16)
    calls = []
    pack = _rgb8.pack

    def fail_after_launch(*args):
        calls.append(pack(*args))
        raise RuntimeError("post-launch failure")

    monkeypatch.setattr(_rgb8, "pack", fail_after_launch)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for cap in (0, x.numel()):
            backend = RelocBackend(d2h_policy=D2HPolicy(cap, force_cut=5), d2h_admission=D2HAdmission())
            try:
                run = backend(gm, (x,))
                if not cap:
                    assert not run.handles and run.rewritten is gm
                    assert not calls
                else:
                    with pytest.raises(RuntimeError, match="post-launch failure"):
                        run(x)
                    assert len(calls) == 1
                assert not backend.stats()["fallbacks"]
            finally:
                backend.close()


@pytest.mark.gpu
def test_malformed_plan_never_reaches_decision_cache(cuda_device, compiler, monkeypatch):
    from reloc_torch import D2HAdmission

    shape = (3, 32, 32)
    fn = conversion(0, 255)
    gm = torch.fx.symbolic_trace(fn)
    artifact = compiler.compile(D2HByteRecipe(shape, 255, 0))
    monkeypatch.setattr(compiler, "compile", lambda recipe: dataclasses.replace(artifact, plan=b"bad"))
    backend = RelocBackend(compiler=compiler, d2h_admission=D2HAdmission())
    try:
        x = torch.rand(shape, device=cuda_device, dtype=torch.float16)
        run = backend(gm, (x,))
        assert run.rewritten is gm and not run.handles
        assert backend.stats()["d2h_admission"]["cache"]["entries"] == 0
        assert backend.stats()["fold_failures"] == {"invalid_artifact": 1}
    finally:
        backend.close()


def test_decision_identity_separates_binding_policy_profile_target_and_options(compiler, monkeypatch):
    from types import SimpleNamespace
    from reloc_torch import D2HAdmission
    from reloc_torch.d2h_admission import DecisionCache
    from reloc_torch import d2h_shadow

    shape = (3, 32, 32)
    machine = dict(gpu="local", torch_threads=8, interop_threads=8, affinity=[1, 2])
    p = profile(compiler, shape, 127, 0, "torch_stages.v1@4/pageable", machine)
    config = D2HAdmission(profile=p, state="warm", context="isolated_inference")
    monkeypatch.setattr(d2h_shadow, "current_target", lambda *_: machine)
    cache = DecisionCache(16)
    artifact = compiler.compile(D2HByteRecipe(shape, 127, 0))
    runtime = SimpleNamespace(capability_identity="v1", d2h_resource_state=lambda: (0, True))
    x = torch.empty(shape, dtype=torch.float16)
    kwargs = dict(config=config, artifact=artifact, policy=D2HPolicy(), transfer={}, triton=True,
                  graph=digest(torch.fx.symbolic_trace(conversion(0, 127)).code), execution=EXECUTION,
                  source=x, compiler=compiler, runtime=runtime)

    def decide(**change):
        return cache.decide(**(kwargs | change))[0]

    assert decide()["selected_id"] == "torch_stages.v1@4/pageable"
    assert decide(source=x.clone())["decision_cache"] == "hit"
    for change in [dict(transfer={"pinning": "pageable"}), dict(policy=D2HPolicy(max_device_bytes=0)),
                   dict(graph="other"), dict(execution=dict(EXECUTION, load="other")),
                   dict(config=dataclasses.replace(config, state="cold")), dict(source=x.transpose(1, 2)),
                   dict(config=D2HAdmission()), dict(triton=False)]:
        assert decide(**change)["decision_cache"] == "miss"
    runtime.capability_identity = "v2"
    assert decide()["decision_cache"] == "miss"
    machine["gpu"] = "other"
    stale = decide()
    assert stale["decision_cache"] == "miss" and stale["action"] == "keep_fx"


@pytest.mark.gpu
def test_admission_declines_surrounding_graph_and_stale_owner(cuda_device, compiler):
    from reloc_torch import D2HAdmission, TransferResources

    shape = (3, 32, 32)
    p = profile(compiler, shape, 255, 0, "triton_pack.v1@5/pageable", target())
    config = D2HAdmission(profile=p, state="warm", context="isolated_inference")
    resources = TransferResources()
    backend = RelocBackend(compute_backend="inductor", transfer_resources=resources,
                           d2h_admission=config)
    fn = conversion(0, 255)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(shape, device=cuda_device, dtype=torch.float16)
            for transform in (lambda x: fn(x).clone(), lambda x: fn(x).contiguous()):
                gm = torch.fx.symbolic_trace(transform)
                run = backend(gm, (x,))
                assert run.rewritten is gm and not run.handles
                assert torch.equal(run(x), transform(x))
            resources.close()
            plain = torch.fx.symbolic_trace(fn)
            run = backend(plain, (x,))
            assert run.rewritten is plain and not run.handles
        stats = backend.stats()
        assert stats["d2h_admission"]["declines"] == {"unknown_fusion_context": 2, "resources_closed": 1}
        assert stats["d2h_admission"]["lookups"] == {"miss": 2, "bypass": 1}
        assert not stats["fallbacks"]
    finally:
        backend.close()
        resources.close()
