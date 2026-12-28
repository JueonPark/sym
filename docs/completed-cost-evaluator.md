# Comparing a D2H rewrite with intact FX

The [native evaluator](../libreloc/include/reloc/CostEvaluator.h) answers
two questions before an FX rewrite. What does one completed call cost in
the supplied context? Does the best feasible implementation have enough
evidence to justify changing the graph?

`pyreloc.estimate` and `pyreloc.select` call the same C++ functions in
`reloc::costmodel`. These calls run offline without allocating tensors or
executing kernels. The [Torch backend](d2h-bytes.md#placement) continues
to use its existing heuristic. The A/B model, `pyreloc.predict`, calibration
files and prefold decisions are independent of this API.

## Example with synthetic measurements

Start with the bytes of a verified [wire v5 plan](reloc-plan-format.md#wire-format-v5).
The numbers below illustrate the decision rule. They carry no calibration claim.

```python
import pyreloc

plan = pyreloc.load_d2h_plan(plan_bytes)
ctx = pyreloc.CostContext(
    plan, graph="demo-graph", endpoint="completed_graph",
    target="demo-system", state="cold", fusion_known=True,
)
row = "torch_stages.v1@0/pageable"
evidence = [
    pyreloc.CompletedCost(ctx, "intact_fx", "base-1",
                         lower_us=200, median_us=210, upper_us=220),
    pyreloc.CompletedCost(ctx, row, "trial-1",
                         lower_us=150, median_us=160, upper_us=170,
                         components_us={"d2h": 60, "cpu": 85}),
]
assert pyreloc.estimate(ctx, row, evidence)["median_us"] == 160
decision = pyreloc.select(plan, ctx, evidence, triton=False, max_device_bytes=0)
assert decision["action"] == "choose"
assert decision["selected_id"] == row
assert decision["comparison"]["saving_lower_us"] == 30
```

In C++, construct the context with `CostContext::forD2H`. Pass the same
`std::vector<CompletedCost>` to `estimate(context, rowId, evidence)` and
`select(plan, context, evidence, capabilities, limits, margins)`. The
[shared cases](../libreloc/test/cost-decisions.txt) exercise both entry points.

## What has to match

The plan key includes the wire version, scale, original cut and each extent.
Wire v5 fixes the stage order and dense layout. The caller supplies the
following fingerprints for the measured and requested calls.

| Field | Scope |
|---|---|
| `graph` | Enclosing graph, adjacent fusion opportunities and backend options |
| `endpoint` | Same start, observable output and promised completion |
| `target` | Machine, device, software and provider versions, affinity and threads |
| `state` | Load, resource generation and cold or reuse state |
| `fusion_known` | Whether this measurement context represents the graph being evaluated |

Use a distinct evidence ID for each measured result. The row ID includes
implementation revision, cut and staging. Only `intact_fx` describes the
original compiled graph. An eager fallback inside a custom op has a separate
cost and cannot serve as the baseline.

Supply a positive median and ordered, finite, nonnegative bounds in
microseconds for one completed call. Include all work needed in the stated
state. Component times explain the total and are never added to it. The
caller supplies the confidence bounds from independent rounds. The
[RFC](https://github.com/JueonPark/sym/issues/401) proposes 95% bounds.
This evaluator performs exact lookup without fitting or
interpolation. Missing, ambiguous or invalid records produce an explicit
`unknown` with a reason. Empty fingerprints and `unknown` cannot match.

## Reading a decision

1. Apply [the native feasibility checks](d2h-bytes.md#inspecting-the-alternatives).
   All 14 rows remain visible. Hard exclusions have no estimate. With
   automatic pinning a pinned row must also beat its matching pageable row
   using the conservative rule below. Its estimate stays visible if this
   comparison excludes it.
2. Rank eligible priced rows by upper latency, peak device scratch, peak
   pinned bytes and stable row ID, in ascending order.
3. By default the lower bound on savings is the incumbent's lower latency
   minus the candidate's upper latency. For paired rounds, set
   `paired=("base-1", lower_saving_us)` on the candidate. The paired bound
   takes precedence only when its baseline evidence ID matches. Negative
   savings are allowed.
4. Require savings strictly greater than
   `max(min_saving_us, relative_margin * baseline_lower_us)`. The defaults
   are 10 µs and 0.05. A tie keeps FX.

`choose` returns the selected row ID. `keep_fx` leaves it unset and reports
a reason, including unknown fusion context, missing baseline, no eligible
or priced candidate, and insufficient gain. The comparison, when available,
identifies the proposed row, the bound used and the required savings.
Neither action modifies the graph.

## Observe the heuristic in Torch

Pass `d2h_shadow=D2HShadow()` to `RelocBackend` for a comparison without
a profile. The default is `None`, which skips the evaluator. With a frozen
[profile](../bench/issue401/CALIBRATION.md), explicitly declare the cost
state and workload that the prediction should describe.

```python
import torch
from reloc_torch import D2HShadow, RelocBackend
from reloc_torch.d2h_profile import D2HProfile

profile = D2HProfile.load(path, sha256=expected_sha256)
backend = RelocBackend(
    compute_backend="inductor",
    d2h_shadow=D2HShadow(profile=profile, state="warm", context="isolated_inference"),
)
try:
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        result = run(x)
    for decision in backend.stats().get("d2h_shadow", {}).get("decisions", []):
        print(decision["decision_id"], decision["proposal"], decision["observed"])
finally:
    backend.close()
```

Use `isolated_inference` only for the single-worker, static full-graph
conversion in the [frozen protocol](../bench/issue401/CALIBRATION.md).
Dynamo can suspend inference mode inside the backend callback. The caller
declares this context. The backend checks the graph, stream, options and
machine identity separately. Additional FX nodes, unknown context, missing
target metadata or an incompatible profile leave the estimate unsupported.
The graph fingerprint normalizes placeholder and intermediate names and
the singleton output wrapper. Operator targets and arguments stay specific
to the conversion. A rebuilt exporter or changed frontend can invalidate a
profile even on the same machine.

For each admitted blocking byte plan the backend scores the original graph
and the candidate catalog before replacing nodes. The compile-time proposal
describes one requested state (default `cold`). It never runs probes,
compiles an alternative or controls dispatch. `heuristic` is the existing
choice including force controls. `observed` counts completed calls, actual
dispatches, bytes and guard fallbacks for that registration. It starts
empty, including when no path fits. The decision ID is independent of the
artifact cache, so two graphs that reuse a plan still get separate counters.
There is no decision cache. Snapshots retain the latest 128 decisions and
an eviction count. Older live graphs still update aggregate totals.

See the [held-out replay and limitations](../bench/issue401/SHADOW.md).
