"""Compile-time comparison of blocking downloads. Never launch a candidate."""
from dataclasses import dataclass
import subprocess
from uuid import uuid4

import pyreloc

from .d2h import selection_options
from .d2h_profile import D2HProfile, ENDPOINT, STATES, current_target, digest


def isolated_graph(gm, candidate):
    """Recreate the isolated calibration graph's names, preserving raw ops."""
    from torch.fx import Graph

    nodes = list(gm.graph.nodes)
    if (len(nodes) != len(candidate.members) + 2 or nodes[0].name != candidate.source
            or tuple(n.name for n in nodes[1:-1]) != candidate.members
            or nodes[-1].op != "output" or nodes[-1].args[0] not in (nodes[-2], (nodes[-2],))):
        return "unknown"
    graph = Graph()
    prev = graph.placeholder("x")
    for node in nodes[1:-1]:
        prev = graph.create_node(node.op, node.target, (prev, *node.args[1:]), node.kwargs)
    graph.output(prev)
    return digest(graph.python_code("self").src)


def execution_context(device, backend, options, context):
    import torch
    stream = "unknown"
    if device is not None and device.type == "cuda":
        stream = ("default" if torch.cuda.current_stream(device) == torch.cuda.default_stream(device)
                  else "nondefault")
    # Dynamo can disable inference mode during its compiler callback. The
    # caller declares the enclosing workload, including fullgraph and load.
    isolated = context == "isolated_inference"
    settings = dict(backend=backend, fullgraph=isolated, dynamic=False)
    if options != {"triton.cudagraphs": False}:
        settings["inductor_options"] = options
    return dict(options=settings, stream=stream,
                mode="inference" if isolated else "unknown",
                overlap="none", input="resident_dense_fp16", output="fresh_pageable_uint8",
                staging="ephemeral", retained_bytes=0, parameter_bytes=0, buffers=1,
                completion="blocking_synchronized", load="single_worker" if isolated else "unknown")


@dataclass(frozen=True)
class D2HComparison:
    """Describe a completed-cost query in one declared resource state."""
    profile: D2HProfile | None = None
    state: str = "cold"
    context: str = "unknown"

    def __post_init__(self):
        if self.profile is not None and not isinstance(self.profile, D2HProfile):
            raise TypeError("profile must be a D2HProfile or None")
        if self.state not in STATES or self.context not in ("unknown", "isolated_inference"):
            raise ValueError("unsupported D2H cost state or context")

    def target(self, graph, device, compiler):
        if self.profile is None or graph == "unknown":
            return {}
        try:
            return current_target(device, compiler)
        except (ImportError, OSError, subprocess.SubprocessError, StopIteration, RuntimeError,
                AttributeError, TypeError, ValueError, IndexError):
            # Unavailable metadata cannot justify a rewrite.
            return {}

    def query(self, program, graph, execution, target):
        if target:
            context, evidence = self.profile.lookup(program, graph=graph, target=target,
                                                    execution=execution, state=self.state)
            return context, evidence, "matched" if evidence else "unmatched"
        status = ("missing" if self.profile is None else
                  "unknown_fusion_context" if graph == "unknown" else "target_unavailable")
        context = pyreloc.CostContext(program, graph=graph, endpoint=ENDPOINT,
                                      target="unknown", state=self.state, fusion_known=graph != "unknown")
        return context, [], status


@dataclass(frozen=True)
class D2HShadow(D2HComparison):
    """Observe one declared resource state without changing the FX rewrite."""

    def evaluate(self, artifact, policy, transfer, triton, selection, rows, *,
                 graph, execution, device, compiler):
        program = artifact.program
        target = self.target(graph, device, compiler)
        context, evidence, status = self.query(program, graph, execution, target)
        proposal = pyreloc.select(program, context, evidence, **selection_options(
            policy, triton, transfer.get("pinning", "auto"), transfer.get("min_pinned_bytes")))
        heuristic = None
        # Both descriptions come from the same ordered native catalog.
        for predicted, row in zip(proposal["rows"], rows, strict=True):
            predicted.update(cut=row["cut"], implementation=row["implementation"],
                             expected_bytes=row["expected_bytes"], wire_dtype=row["wire_dtype"])
            if row is selection:
                heuristic = dict(row, id=predicted["id"])
        return dict(decision_id=uuid4().hex, phase="compile", decision_cache="disabled",
                    profile_status=status, profile_sha256=self.profile.sha256 if self.profile else None,
                    graph=graph, plan_sha256=artifact.manifest["plan_sha256"], target=context.target,
                    state=self.state, execution=context.state, original_cut=artifact.recipe.original_cut,
                    shape=artifact.recipe.shape, scale=artifact.recipe.scale,
                    proposal=proposal, heuristic=heuristic,
                    observed=dict(row_id=None, executions=0, bytes=0, dispatches={}, fallbacks={}))
