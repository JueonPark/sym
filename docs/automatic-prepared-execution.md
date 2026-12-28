# Automatic prepared execution

`RelocBackend(prepared_execution=True)` lowers supported captured H2D regions to
prepared execution. It consumes the artifact produced by the existing FX importer
and compiler, including the compiler's layout, value stages and parameter
coordinates. It does not construct workload-specific recipes or register a
handwritten producer as generated fusion. The compatibility default remains
`False`; qualification results and the admission policy are recorded in
[the qualification report](../bench/issue265/RESULTS.md).

```python
import torch
from reloc_torch import RelocBackend, PreparedExecutionPolicy

backend = RelocBackend(
    prepared_execution=PreparedExecutionPolicy(),
    transfer_options={"pinning": "pinned", "n_streams": 1},
)
run = torch.compile(
    lambda x: x.transpose(0, 1).contiguous().to("cuda:0", torch.float16),
    backend=backend, fullgraph=True, dynamic=True,
)
with torch.no_grad():
    for _ in range(3):  # First occurrence admits; later calls can reuse preparation.
        result = run(torch.randn(512, 1024))
print(backend.stats()["prepared_execution"])
backend.close()
```

## Admission and execution

The frontend first applies its existing metadata, inference, symbol, extent and
promised-output guards. Empty, unsupported stride/offset/dtype and singleton
specializations retain the original-region behavior. The prepared adapter then
applies a generic byte/reuse policy; rejection runs the saved original once.
There is no runtime timing probe. Size and reuse thresholds are heuristics, not a
universal performance guarantee.

For typed artifacts, native capability determines which rows are legal for the
current shape and exact parameter values. The `device` policy prefers a device
layout, then fewer host stages, then smaller wire/temp requirements among legal
accelerated rows. `row_policy="cpu"` is a qualification control. In particular,
nonzero zero points can exclude a GPU dequantization row even when shape and
parameter addresses are unchanged. This is checked on every new value revision.

Parameter-free typed and layout regions reuse a prepared native group and its
validated metadata. Current source storage and newly allocated output storage
are bound on each call. Indexed regions reuse a descriptor specialization, but
snapshot and validate the current indices and construct an indexed native program
on **every** call. Index program construction and report conversion are counted;
this path does not claim native group reuse.

Current scale/zero-point tensors are snapshotted before revision lookup and
compared again immediately before execution. A prepared call is single-use.
Source metadata, parameter values and index values may not change between
preflight and execution; callers must not concurrently mutate operands during a
transfer. Held outputs remain independent of later calls and resource retirement.
Errors after the launch decision are terminal and never replay the saved graph.

## Shared prepared placement

Use `PreparedPlacement` to compare measured completion times **after** the
usual size and reuse checks. The default `device` heuristic, the `cpu`
control and the default backend setting are unchanged. This mode covers
blocking layout and typed H2D groups with a single member. Indexed
transfers keep their existing index binding and execution rules.

```python
import torch
from reloc_torch import PreparedExecutionPolicy, PreparedPlacement, RelocBackend

selector = PreparedPlacement()
backend = RelocBackend(prepared_execution=PreparedExecutionPolicy(row_policy=selector))
try:
    run = torch.compile(lambda x: x.t().contiguous().half().to("cuda:0"),
                        backend=backend, fullgraph=True, dynamic=True)
    x = torch.randn(512, 256)
    with torch.no_grad():
        run(x)  # First use goes through the original region.
        result = run(x)
    record = backend.stats()["prepared_execution"]["last_decision"]
    print(record["selected_id"], record["reason"], record["rows"])
finally:
    backend.close()
```

Without a profile the prepared incumbent handles the admitted call. Its ID
is `typed.v1/h2d/cpu_reference` or `prepared.v1/h2d/layout_cpu`. Typed
alternatives come from native capability, including distinct implementations
that send the same number of bytes. The layout alternative
`prepared.v1/h2d/layout_cuda` uses the native group eligibility check.
Device scratch alone can exclude a row that exceeds the per-context live
budget. The allocator checks all actual allocations and owns pinning.

For calibration, wrap a call in `with selector.force(row_id):`. This
thread-local override rejects unavailable IDs. Match the starting resource
state before timing each implementation. Collect completed wall times,
including synchronization, and use a fresh process for each independent
round. The [collector](../bench/issue401/prepared.py) shows how to build
a `PlacementProfile` from these measurements. Assign it to
`selector.profile` before the next call. Use separate profiles for distinct
priming sequences when they share a row state.

Each observation copies `family`, `shape`, `strides` and `context` from
the latest decision, plus the row's `path` and `wire_bytes`. Use the row's
`id` as `implementation_id` and `state` as `resource_state`. Include a
unique `evidence_id` and the interval `lower_ms`, `completed_ms`, `upper_ms`.
The profile uses the record's `execution` and the result of
`reloc_torch.placement.hardware("cuda:0", require_locality=False)` on the
measured device. The optional `context` argument accepts the same load and
overlap settings as [completed placement](completed-placement.md).
The shared evaluator requires exact observations and keeps the incumbent
when the target differs, evidence is missing or the saving is insufficient.

The family binds the plan, symbols and exact parameter revisions. A scale or
zero-point edit requires a fresh capability check and matching evidence.
The decision also depends on the scratch owner and the last completed row
for this specialization.

- `warm` means that row completed with retained scratch and the observed
  owner generation and allocation counters still match.
- `growth` means the owner retains scratch, but even its aggregate device
  capacity or the CPU row's host capacity is too small.
- `cold` covers the remaining cases, including a cleared owner and unknown
  reuse. These states describe observed scratch, not guaranteed leases.

Preflight fixes the row for each invocation. A changed generation, growth
or eviction observed before submission invalidates the pending call.
Execution never reranks it. The last decision describes the latest shared
preflight, including its exclusions, cache status and cost decision.
Check bypass, fallback and native dispatch counters for actual execution.
See the [held-out results](../bench/issue401/PREPARED.md) before opting in.

## Lifetimes and bounds

The existing compiler-artifact cache, automatic specialization cache and native
scratch owner have separate lifetimes. Defaults bound the automatic cache to
32 entries and 256 KiB of copied parameter keys. Admission and negative entries
share these bounds. Keys contain plan bytes, bindings, tensor metadata, device
and exact parameter dtype/extents/bytes. They contain no live tensor references.
An oversized parameter revision falls back before insertion. Native copies of
parameters and artifact metadata are additional memory, measured separately.

Eviction drops the cache's reference. A preflighted call retains its entry until
completion, so eviction cannot invalidate that call. Consequently outstanding
caller-owned calls can retain more entries than the cache limit. Owner close
drains all surviving handles; subsequent submission is rejected. Inherited use
is rejected by PID checks before acquiring Python locks. Execution is serialized
within one automatic manager, while independent adapters may share the native
resource owner.

The adapter borrows its existing `TransferResources` for prepared submission.
There is no second scratch/worker budget. Each used device/kind has a private
ordering stream; scratch contexts, staging, workers and internal streams remain
subject to the supplied native resource limits. `FastTransfers(resources=owner)`
also exposes borrowed ownership: closing the wrapper drains its handles without
closing the supplied owner.

[Blocking D2H byte plans](d2h-bytes.md) have their own placement and
execution path under either setting of `prepared_execution`. They select
Torch stages or a shared handwritten Triton packer after compiler verification.

Explicit placement, ordinary D2H, per-call resources (`transfer_resources=None`), custom
gather pools, explicit multiple streams, automatic thread count and configured
pinning thresholds use the legacy adapter with a recorded bypass reason. A custom
runtime owns its policy and rejects backend-level prepared configuration.
An externally supplied `TransportAdapter` with prepared execution enabled is
also rejected: its cumulative native counters cannot be attributed to one
backend. Enable preparation on each backend and pass the same
`transfer_resources=owner` to share resources while keeping execution counters
independent. A backend-owned adapter is reserved for that backend's execution;
direct adapter calls have adapter-wide statistics.
Unconfigured `pinning="auto"` remains conservative/pageable. Disabling prepared
execution preserves the original adapter and its configuration.

## Measuring reuse independently

`PreparedExecutionPolicy(cache_specializations=False)` rebuilds the bound program
for each admitted call. With `min_reuses=0` it retains no shape or parameter
keys. A positive reuse threshold keeps a bounded history of occurrences so
that disabling program reuse preserves the admission decision. In that case
`cache_entries` includes those history records and `cache_misses` counts new
keys. `preparations` counts rebuilt programs or indexed descriptor entries.
`reuse_groups=False` constructs a native group per submission while retaining
the normal program cache, validation, output allocation and completion accounting.
Both switches default to true when automatic preparation is enabled. Indexed
calls bind current indices every time and already use per-call native programs.

The [automatic lowering qualification](../bench/issue272/README.md) compares
these switches on the original changing-shape traces and checks what the
compiler selected on previously unseen chains and parameter revisions.

## Diagnostics

`stats()["prepared_execution"]` reports attempts at the adapter boundary,
preparations, ready-entry hits, misses, evictions, exclusions, legacy bypasses,
retained entries/key bytes, live parameter snapshot bytes/time, preparation time,
per-call index binding, successful executions and actual native dispatch rows.
Frontend exclusions before this boundary remain in the existing fallback and
capture-exclusion maps: these counts describe different events and must not be
added together as a request count.

`preparation_ns` includes snapshot and cache/admission work, including excluded
requests, but excludes earlier frontend guards and compilation. Snapshot timing
is a subset, not additive. Parameter rechecks remain included in completed-call
latency. Dynamo/Inductor/plan compilation counts are independent of preparation.

Typed execution/payload/dispatch totals merge compact native aggregates into the
backend snapshot. Parameter-free prepared groups need no detailed report
materialization. Indexed calls still materialize one report each. Per-call legacy
staging explanations remain legacy-only; prepared staging is exposed through
aggregate native resource counters and explicitly marked by `staging_reporting`.
This prevents a missing detailed explanation from being presented as zero staging
work. Close retains cumulative execution counters and clears live cache gauges.
