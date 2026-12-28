"""A shadow decision is observational. Only the compatibility row executes."""
import pytest
import torch
import pyreloc

from bench.issue401.calibrate import conversion
from reloc_torch import D2HPolicy, RelocBackend


def test_shadow_requires_an_explicit_configuration():
    from reloc_torch import D2HShadow

    assert "d2h_shadow" not in RelocBackend().stats()
    with pytest.raises(TypeError):
        RelocBackend(d2h_shadow=True)
    with pytest.raises(ValueError):
        D2HShadow(state="speculate")
    with pytest.raises(TypeError):
        D2HShadow(profile={})


def test_missing_profile_4k_reports_keep_and_preserves_all_rows(compiler):
    from reloc_torch import D2HShadow
    from reloc_torch.recipe import D2HByteRecipe
    from reloc_torch.d2h import choose

    compiled = compiler.compile(D2HByteRecipe((3, 2160, 3840), 255, 0))
    policy = D2HPolicy(max_device_bytes=96 << 20, allow_triton=False)
    pick, rows = choose(compiled, policy, triton=True)
    shadow = D2HShadow()
    record = shadow.evaluate(compiled, policy, {}, True, pick, rows, graph="isolated",
                             execution={}, device=None, compiler=compiler)
    assert record["heuristic"]["cut"] == 4
    prediction = record["proposal"]
    assert prediction["action"] == "keep_fx" and prediction["reason"] == "baseline_cost_unknown"
    assert len(prediction["rows"]) == 14
    assert [r["cut"] for r in prediction["rows"] if not r["exclusion"]] == list(range(5))
    assert record["profile_status"] == "missing"
    assert record["observed"]["executions"] == 0


@pytest.mark.gpu
def test_shadow_preserves_graph_and_joins_interleaved_calls(cuda_device, monkeypatch):
    from reloc_torch import D2HShadow
    original = pyreloc.select
    evaluations = []

    def observe(*args, **kwargs):
        evaluations.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pyreloc, "select", observe)
    gm = torch.fx.symbolic_trace(conversion(0, 255))
    reference = RelocBackend()
    shadow = RelocBackend(d2h_shadow=D2HShadow())
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand((2, 1, 17), device=cuda_device, dtype=torch.float16)
            ordinary = reference(gm, (x,))
            assert evaluations == []
            one, two = shadow(gm, (x,)), shadow(gm, (x,))
            assert len(evaluations) == 2
            assert ordinary.rewritten.code.replace(ordinary.handles[0], "H") == one.rewritten.code.replace(one.handles[0], "H")
            assert torch.equal(two(x), ordinary(x))
            assert torch.equal(one(x), ordinary(x))
            assert torch.equal(two(x), ordinary(x))
            bad = x.as_strided(x.shape, (17, 1, 1))
            assert torch.equal(one(bad), gm(bad))
            assert len(evaluations) == 2
        info = shadow.stats()
        assert info["dispatches"] == reference.stats()["dispatches"]
        a, b = info["d2h_shadow"]["decisions"]
        assert a["decision_id"] != b["decision_id"]
        assert [a["artifact_cache"], b["artifact_cache"]] == ["miss", "memory"]
        assert a["observed"]["fallbacks"] == {"source_layout": 1}
        assert b["observed"]["fallbacks"] == {}
        for record, count in [(a, 1), (b, 2)]:
            observed = record["observed"]
            assert observed["executions"] == count
            assert observed["row_id"] == record["heuristic"]["id"]
            assert observed["bytes"] == count * record["heuristic"]["expected_bytes"]
        a["observed"]["bytes"] = 0
        assert shadow.stats()["d2h_shadow"]["decisions"][0]["observed"]["bytes"] > 0
    finally:
        shadow.close()
        reference.close()


@pytest.mark.gpu
def test_inductor_shadow_matches_profile_but_runs_heuristic(cuda_device):
    from reloc_torch import D2HShadow
    from reloc_torch.d2h_profile import D2HProfile, descriptors, digest
    from reloc_torch.compiler import CompilerClient
    from reloc_torch.recipe import D2HByteRecipe
    from bench.issue401.calibrate import target
    from bench.issue401.protocol import EXECUTION

    recipe = D2HByteRecipe((3, 32, 32), 127, 5)
    fn = conversion(5, 127)
    artifact = CompilerClient.from_environment().compile(recipe)
    rows = descriptors(artifact.program)
    for name, row in rows.items():
        t = 30 if name == "torch_stages.v1@0/pageable" else 120
        row.update(cold=[t] * 7, warm=[t] * 7)
    case = dict(plan_hex=artifact.plan.hex(), graph=digest(torch.fx.symbolic_trace(fn).code),
                shape=list(recipe.shape), strides=[1024, 32, 1], scale=127, original_cut=5, rows=rows)
    profile = D2HProfile.build(target=target(), execution=EXECUTION, cases=[case],
                               provenance={"rounds": list("abcdefg")})
    backend = RelocBackend(compute_backend="inductor", d2h_shadow=D2HShadow(
        profile=profile, state="warm", context="isolated_inference"))
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand(recipe.shape, device=cuda_device, dtype=torch.float16)
            run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            assert torch.equal(run(x), fn(x))
            assert torch.equal(run(x), fn(x))
        record, = backend.stats()["d2h_shadow"]["decisions"]
        assert record["profile_status"] == "matched"
        assert record["proposal"]["selected_id"] == "torch_stages.v1@0/pageable"
        assert record["proposal"]["baseline"]["evidence_id"]
        assert record["observed"]["row_id"] == "triton_pack.v1@5/pageable"
        assert record["observed"]["executions"] == 2
    finally:
        backend.close()


def test_evicted_decisions_cannot_receive_another_graphs_execution():
    from reloc_torch.diagnostics import Diagnostics

    stats = Diagnostics()
    row = dict(implementation="torch_stages", id="torch_stages.v1@0/pageable")
    for i in range(129):
        stats.record_shadow(dict(decision_id=str(i), observed=dict(
            row_id=None, executions=0, bytes=0, dispatches={}, fallbacks={})), "memory")
    stats.record_d2h(row, 2, "0")
    stats.record_fallback("source_layout", "0")
    report = stats.snapshot()
    assert report["d2h_bytes"]["executions"] == 1
    assert report["d2h_shadow"]["evictions"] == 1
    assert len(report["d2h_shadow"]["decisions"]) == 128
    assert all(r["observed"]["executions"] == 0 and not r["observed"]["fallbacks"]
               for r in report["d2h_shadow"]["decisions"])


def test_surrounding_graph_cannot_borrow_isolated_evidence():
    from types import SimpleNamespace
    from reloc_torch.d2h_profile import digest
    from reloc_torch.d2h_shadow import isolated_graph

    fn = conversion(0, 255)
    isolated = torch.fx.symbolic_trace(fn)
    nodes = list(isolated.graph.nodes)
    candidate = SimpleNamespace(source=nodes[0].name, members=tuple(n.name for n in nodes[1:-1]))
    assert isolated_graph(isolated, candidate) == digest(isolated.code)
    wrapped = torch.fx.symbolic_trace(lambda x: fn(x).clone())
    assert isolated_graph(wrapped, candidate) == "unknown"


@pytest.mark.gpu
def test_4k_without_triton_preserves_heuristic(cuda_device):
    from reloc_torch import D2HShadow

    policy = D2HPolicy(96 << 20, allow_triton=False)
    backend = RelocBackend(d2h_policy=policy, d2h_shadow=D2HShadow())
    fn = conversion(0, 255)
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            x = torch.rand((3, 2160, 3840), device=cuda_device, dtype=torch.float16)
            run = backend(torch.fx.symbolic_trace(fn), (x,))
            assert torch.equal(run(x), fn(x))
        record, = backend.stats()["d2h_shadow"]["decisions"]
        assert record["proposal"]["action"] == "keep_fx"
        assert record["proposal"]["reason"] == "baseline_cost_unknown"
        assert record["observed"]["row_id"] == "torch_stages.v1@4/pageable"
        assert record["observed"]["bytes"] == 99532800
    finally:
        backend.close()


def test_shadow_preserves_excluded_forced_cut(compiler):
    from reloc_torch import D2HShadow
    from reloc_torch.recipe import D2HByteRecipe
    from reloc_torch.d2h import choose

    artifact = compiler.compile(D2HByteRecipe((3, 32, 32), 127, 5))
    policy = D2HPolicy(max_device_bytes=0, force_cut=5)
    pick, rows = choose(artifact, policy, triton=False)
    record = D2HShadow().evaluate(artifact, policy, {}, False, pick, rows, graph="unknown",
                                  execution={}, device=None, compiler=compiler)
    assert pick is record["heuristic"] is None
    assert record["proposal"]["action"] == "keep_fx"
    assert all(row["exclusion"] for row in record["proposal"]["rows"])
    assert record["observed"]["row_id"] is None
