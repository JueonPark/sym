# Plan-driven typed dispatch (R3, issue [#147](https://github.com/JueonPark/sym/issues/147))

R3 executes C3's typed bound plans ([reloc-export.md](reloc-export.md),
[libreloc/README.md](../libreloc/README.md#typed-plans-c3-issue-143)) through
qualified paths and reports what it did. Three questions are kept apart:

1. **Capability** (`reloc::dispatch::queryCapability`, `pyreloc.query_capability`):
   which implementations are semantically equivalent to the reference and
   actually exist for this program, direction and device end. Pure; no cost
   model; the answer never changes the requested precision or drops a stage.
2. **Policy** (`prepareDispatch` / `selectImplementation`, `pyreloc.select_dispatch`):
   `original_cpu` forces the CPU reference pipeline, `auto` consults the
   central cost model ([CostModel.h](../libreloc/include/reloc/CostModel.h),
   issue [#111](https://github.com/JueonPark/sym/issues/111)) when a calibration is given and translates its advice to an
   eligible row or falls back with a recorded reason; an explicit row label
   is for tests and conformance evidence. Cost estimates rank; they never
   grant capability.
3. **Execution** (`executeDispatch`, `pyreloc.execute_dispatch`): exactly the
   selected row runs through R2's `CopyBackend` (host or CUDA), blocks until
   this request's work completed, and fills the report. Failures after the
   launch decision propagate; no second path is tried.

The Torch bridge is `reloc_torch.dispatch.prepare_typed_transfer(compiled,
source, device, *, parameters, policy="auto", calibration=None, completed=None)` and
`execute_typed_transfer(request) -> DispatchResult(tensor, report)`;
parameters are CPU tensors bound **by declared name**, snapshotted at
preparation and re-checked by value at execution.

For related weights or KV tensors, the [grouped transfer API](grouped-transfers.md)
accepts fresh typed/layout preparations and completes them with one barrier,
independent output storage, shared compatible parameter uploads and bounded
scratch. Callers choose the group at their consumer's completion boundary.
For repeated transfers of one shape from eager code, the
[fast transfer programs](fast-transfers.md) bind a recipe once and execute
each call (or group) through a single native entry point.

The optional Torch frontend [completed-cost placement policy](completed-placement.md)
ranks native Torch, CPU-transform and GPU-transform calls using compatible
whole-call observations. It is separate from this lower-level typed dispatch
cost model and from pinned/pageable allocation selection.

The [cross-boundary region model](relocation-regions.md) gives the conditions
for forwarding producer storage, writing into a fresh consumer result, and
recycling storage after asynchronous use.

## Program model and the reference

A typed bound plan is one layout (an index map with fused pad fills in the
result dtype) plus ordered element-wise stages. Every valid source element
flows source scalar → stage 0 → … → stage S−1 → its destination cell; a
per-channel stage selects its parameter with the channel map evaluated over
the **logical result coordinates** (C2). Pads carry the original fill folded
to whatever boundary they are observed at. `reloc::typed::executeHost`
([TypedExecute.h](../libreloc/include/reloc/TypedExecute.h)) is the CPU
reference for the whole program and for any contiguous stage range
`[from, to)`: it reads the dense source layout at boundary `from`, writes the
dense padded result layout at boundary `to`, and refuses a cut where a pad
has not entered yet (`pads_not_settled`). The implemented C1 tables:

| Stage | Reference arithmetic | Reference function |
| --- | --- | --- |
| cast f32 → f16 `ieee_rne` | RNE, overflow → inf, subnormals kept | `quant::narrowF32F16` |
| cast f16 → f32 `exact` | exact | `quant::widenF16F32` |
| quantize f32 → s8 `symmetric_rne` | `inv = fl32(1/scale)` once per parameter element; `rne(clamp(x·inv, −128, 127))`, NaN → −128 | `quant::quantizeOneF32S8` |
| dequantize s8 → f32 `affine` | `fl32((q − zp) · scale)`, one rounding, any zero point in range | inline |

Anything else (other type pairs, other policies) is `unsupported_stage`
before any buffer is touched, for every row including the reference.

### CPU kernels

`cpu_reference` and CPU portions of split rows share qualified CPU kernels;
the name denotes C1 semantics, not forced scalar execution. The dispatch
report's `host_kernel` identifies the selected family:

| Family | Qualification and execution |
| --- | --- |
| `contiguous_cast` | Unit inner source/destination strides, single f32→f16 cast; existing runtime-qualified SIMD conversion, including scalar tails. |
| `contiguous_stages` | Unit inner strides; eligible ordered casts/dequantization execute in registers, other stages use typed blocks of at most 256 elements. |
| `tiled_transpose` | Dense rank-two source transpose, unit inner destination stride, optional result padding; 32×32 tiles, shared AVX2 32-bit transpose, constant-width 8/16-bit traversal, then contiguous value stages. |
| `tiled_transpose_runs` | Dense transpose with at most 32 output columns and physically adjacent output rows. A whole tile becomes one stage run; logical channel boundaries still split the run. This also handles rank-three permutations coalesced to such a matrix. |
| `strided_runs` | Pad-free rank-three layout with unit inner strides on both sides; existing contiguous conversions and source-oriented traversal. |
| `indexed_rows` | Existing checked indexed-row copy/conversion path. |
| `generic` | Other strides or channel expressions; checked coordinate and scalar-stage evaluation. |
| `direct_dense` / `not_applicable` | Direct upload bypasses host work / no CPU layout or value stages. |

Buffered/tiled stages reuse qualified narrowing and quantization kernels and
add AVX2/F16C widening and AVX2 dequantization, with portable scalar fallbacks.
There are no global ISA flags. Widening preserves the scalar reference's
NaN bit patterns; dequantize/cast chains retain both roundings. External
buffers may be unaligned. Tiles use global logical padding coordinates and
chunk-local destination storage.

Ordered f32/f16 cast chains, optionally preceded by s8→f32 dequantization,
are classified once per execution range into a bounded `StageRun`. Six
ahead-of-time AVX2/F16C loop variants keep intermediate values in registers;
portable scalar execution and scalar tails preserve the same stages. Every
half conversion remains, including repeated roundtrips, and dequantization
performs a binary32 multiply before narrowing. Initial half widening restores
the reference's signaling-NaN payload bits. BF16, quantize and unsupported
channel expressions retain the existing qualified fallback. This is automatic
plan-driven kernel specialization, not arbitrary machine-code generation.

Short-row tile batching removes per-row stage calls and buffer copies when
the output strides prove adjacency; it does not change the tile's logical
coordinates. Padding still performs its full stage-correct fill pass before
valid elements are written. Fixed-width stores remove dynamic per-element
`memcpy` calls from that fill; the pass itself is not eliminated.

Specialized per-channel stages require a proved logical result coordinate,
valid parameter bounds, and a channel block at least as long as the inner
run. Runs split at channel boundaries. `(dN mod M)` is equivalent to `dN`
only when the bound positive modulus covers that axis's entire padded
logical extent. Wrapping expressions and inner-channel variation retain
the generic evaluator and its errors. This same proof can qualify an outer
channel for the existing device/prefold kernels.

Each typed chunk independently chooses useful worker partitions. Tiled and
buffered stages require roughly 256 KiB of input-plus-output traffic per
worker; direct contiguous casts and indexed rows use the 1 MiB gather
floor. Tiny windows execute inline, while compute-heavy generic evaluation
keeps its existing row partitioning. Retained pools keep their configured
capacity; unused workers sleep. These are bounded ahead-of-time kernels:
less than 8 KiB of tile/value arrays per worker, plus scalar frame overhead,
no shape-specific generated code or code cache. The stage descriptor has
constant size and is local to the call. The source compiler and its bounded
frontend artifact caches are unchanged. Empty and nondense source descriptors
remain rejected before native execution; the compiler frontend retains its
existing Torch fallback for these inputs.
[Issue #226 measurements](../bench/issue226/README.md) separate
isolated kernel and completed-call performance.

## Capability table

`S` is the stage count, `k` a stage boundary (0 = source side). "Wire" is the
tensor that crosses the link; its byte count is derived from the actual
partition (`typed::bytesAt`), never from a guessed ratio. Every row was
compared bit for bit against `executeHost` (`DispatchTest.cpp`,
`CudaDispatch.*` on an RTX 2080 Ti with CUDA 12.6.3; `test_typed_dispatch.py`
and `torch_frontend/test_dispatch.py -m gpu` against a NumPy oracle).

| Row | Direction | What runs where | Wire | Conditions | Method class |
| --- | --- | --- | --- | --- | --- |
| `cpu_reference` | H2D, D2H | CPU: layout + every stage; then the dense copy (H2D: result → device; D2H: device source → pinned staging first) | H2D: destination bytes; D2H: source bytes | every supported program, host or CUDA backend. **This is `original_cpu`.** | A (H2D) / B (D2H) |
| `cpu_stages_cuda_stages@k` | H2D (CUDA) | CPU: layout + stages `[0,k)` into the result layout with the fills folded to `k`; device: stages `[k,S)` element-wise | `bytesAt(k)` in the result layout | `padsSettledBy(k)`; every stage in `[k,S)` device-qualified (below) | A |
| `cuda_stages_then_cpu@k` | D2H (CUDA) | device: stages `[0,k)` element-wise in the **source** layout; CPU: layout + stages `[k,S)` + final fills | `bytesAt(k)` in the source layout | every stage in `[0,k)` device-qualified in the source layout | A |
| `cuda_dequant_relocate` | H2D (CUDA) | raw s8 source to the device; `dequantRelocateS8F32` (layout + stage 0 fused); stages `[1,S)` element-wise | source bytes | stage 0 = dequantize, zero point 0, per tensor or channel = coalesced outer axis (= result axis 0); no pads; rank ≥ 2; unit inner dst stride; later stages device-qualified | B |
| `cuda_relocate_f32` | H2D (CUDA) | raw f32 source to the device; `relocateF32` (layout); stages `[0,S)` element-wise | source bytes | f32 source; no pads; rank ≤ 8; every stage device-qualified | B |

**Device-qualified element-wise stages** (checked against the numerical
contract; cast NaN payload/sign is outside C1 bit-exact conformance):

| Stage | Kernel | Restriction |
| --- | --- | --- |
| cast f16 → f32 exact | `cuda::convertF16F32` | none |
| cast f32 → f16 ieee_rne | `cuda::convertF32F16` | none; non-NaN values bit exact, NaN-ness preserved |
| cast f32 → bf16 ieee_rne / bf16 → f32 exact | `cuda::convertF32BF16` / `cuda::convertBF16F32` | none; non-NaN values bit exact, NaN-ness preserved |
| dequantize affine followed by cast f32 → f16 | `cuda::dequantS8F16` (one launch, no f32 intermediate; `RELOC_ABLATE=unfused_dequant_f16` restores the two-kernel chain) | as dequantize affine |
| quantize symmetric_rne | `cuda::quantizeF32S8` | per tensor; per channel only when the channel map is the outermost axis of the buffer the kernel runs over (result axis 0 for H2D; for D2H, source axis 0 mapped one-to-one to a result axis) — `channel_not_outer_result_axis` / `channel_not_source_outer_axis` otherwise |
| dequantize affine | `cuda::dequantS8F32` | zero point 0 only (`no_cuda_kernel:nonzero_zero_point`); channel rule as above |

Exclusions are stable strings in `Capability.excluded` (`pads_not_settled`,
`stage j: <reason>`, `stage 0 is not a dequantize`, `layout has pads`,
`rank below two`, `rank above eight`, `source is not f32`,
`inner destination stride is not one`, `channel axis is not the coalesced
outer axis`, `no_cuda_device`). Without a CUDA backend only `cpu_reference`
is eligible, so CPU-only CI exercises the whole forced pipeline host-to-host.

Not implemented on purpose: int4 (no typed operation), a PyTorch-style
affine quantize (nonzero zero point, NaN → qmax), any inverse of a lossy
stage (D2H runs the **forward** program; the inverse-layout scatter API is
layout-only), device-resident parameter tensors (see below), and cuts where
a pad enters later than the cut.

## Policy and placement reasons

| Policy | Row | `placement_reason` |
| --- | --- | --- |
| `original_cpu` | `cpu_reference` | `forced`; when the program has no reference path the request fails with the program's code (`unsupported_stage`, `invalid_parameter`) and is **not** reported as forced |
| `auto`, one eligible row | `cpu_reference` | `only_qualified_path` |
| `auto`, no calibration | `cpu_reference` | `no_calibration` |
| `auto`, calibration lacks the keys for this pattern / wire ratio | `cpu_reference` | `model_missing_keys` |
| `auto`, decision A | cheapest-wire class-A row (`cpu_stages_cuda_stages@k` or `cpu_reference`) | `cost_model_prefers_a` |
| `auto`, decision B | cheapest-wire class-B row | `cost_model_prefers_b`; `advice_unavailable_path` (falls back to the class-A row) when no B row is eligible |
| `auto`, decision APrefold | the class-A row | `prefold_requires_prepared_artifact` (prefolding is T4's; the dispatcher never quantizes a weight to use it) |
| `auto` with `completed` | best supported improvement or `cpu_reference` | `profitable`, `baseline_cost_unknown`, `no_priced_candidate`, `no_eligible_candidate` or `insufficient_gain` |
| explicit label or typed ID | that row | `explicit_selection`; `implementation_unavailable` when it is not eligible |

With A/B calibration, `auto` calls `costmodel::decide(model, classify(layout), sourceBytes, r,
threads)` with `r` = (cheapest class-A wire) / source bytes. Missing
calibration therefore changes placement only; it never disables the
reference nor authorizes another precision.

### Opt in to completed costs for typed v1

For standalone typed H2D and D2H transfers, supply `completed=` instead of
an A/B calibration. The [shared evaluator](completed-cost-evaluator.md)
compares the completed time of every eligible alternative with the CPU
reference. This API runs after the caller has committed to a typed transfer.
FX admission and the allocation policy remain independent.

Each capability entry has a direction-scoped `id`, such as
`typed.v1/h2d/cpu_stages_cuda_stages@0` or
`typed.v1/h2d/cuda_dequant_relocate`. Even when the wire bytes agree,
each row keeps its own cost. Pass the ID as `implementation=` to force a
qualified row. Explicit routing takes precedence, followed by
`policy="original_cpu"`. Indexed, masked and pooled producers use their
existing labels and have no typed v1 ID.

For example, given a bound plan and measurements of that same binding
in microseconds, build a profile once and reuse it for matching requests.

```python
ctx = pyreloc.typed_cost_context(
    bound, "h2d", "cuda", target=measured_target, state=measured_state, threads=8)
evidence = [
    pyreloc.CompletedCost(ctx, row_id, sample_id, lower_us=lo, median_us=mid, upper_us=hi)
    for row_id, sample_id, lo, mid, hi in measurements
]
costs = pyreloc.TypedCosts(target=live_target, state=live_state, evidence=evidence)
template = pyreloc.prepare_dispatch_template(bound, "h2d", "cuda", completed=costs)
print(template.selection, template.cost_decision)
request = pyreloc.prepare_dispatch_from_template(template, source_view, destination_view)
```

The caller supplies the live hardware and software fingerprint and the
execution state. Include pinning, streams, buffers, resource reuse and
completion settings in that state. Rebuild the profile with the new live
identities when they change. Dispatch cannot infer these settings from
the plan or check options supplied later at execution. The native lookup
also checks direction, device kind, threads, bound layout, stage arithmetic,
shapes and exact parameter bytes. The printable `plan_key` omits parameter
values and is insufficient as a cache key on its own.

The selector ranks alternatives by upper time bound, device scratch and ID.
It requires a saving strictly above the larger of 10 µs and 5% of the CPU
lower bound by default. A matching paired bound takes precedence over
subtracting the candidate upper bound from the CPU lower bound.
Missing, ambiguous or invalid evidence leaves that row unpriced.
The decision records exclusions and the comparison. Its `pinned_bytes`
field is zero because typed rows reserve no pinned capacity at selection.
See the execution report for actual staging.

In Torch, pass the same `completed=costs` to `prepare_typed_transfer`.
The cached native template owns the selected row. Execution rechecks live
inputs and binds fresh views without consulting the profile again.
The report's `id` identifies the executed implementation and `policy`
is `completed` even when the comparison keeps the CPU reference.
The [local H2D study](../bench/issue401/TYPED.md) missed the held-out
targets. The default remains unchanged.

## Byte accounting

The report is scalar-only (no tensors, no pointers) and carries:

| Field | Meaning |
| --- | --- |
| `source_bytes` | the caller's dense source tensor |
| `wire_bytes` | the selected row's wire tensor (`bytesAt(wire_boundary, layout)`) |
| `destination_bytes` | the padded result (`== layout.total_bytes`) |
| `parameter_bytes` | every bound parameter snapshot (host) |
| `payload_bytes_transferred` | **observed** link traffic of the executed row: the wire tensor plus every device parameter upload the row needed (a representation footprint is not an observed total) |
| `device_temp_bytes` | device scratch the row allocates itself (intermediate boundaries, the raw source copy for the B rows) |
| `implementation`, `policy`, `placement_reason`, `method`, `wire_boundary`, `artifact_version` (= typed wire format 1), `executed` | selection and outcome |

Example (`quant_dequant_sym`, f32 → s8 → f32, N = 16, H2D): source 64,
`cpu_reference` wire 64, `cpu_stages_cuda_stages@1` wire 16, destination 64,
parameters 8; the D2H reference moves 64 bytes of source.

## Parameters and lifetimes (Task 4)

- Runtime parameters enter **by declared name** as `(dtype, extents, bytes)`
  snapshots; `bindTyped` copies and validates them (dtype, rank, channel
  length, byte size, finite positive scales, zero points in range). The
  bridge snapshots the CPU tensor values at `prepare_typed_transfer` and
  re-reads them at `execute_typed_transfer`: a changed value (in place or by
  replacement) is `stale typed transfer: parameter '<name>' changed after
  preflight`, a re-preparation re-validates and produces fresh results, and
  an invalid updated value fails preflight (`bind_error`).
- Device-resident parameter tensors are the stable exclusion
  `device_parameters_unavailable`: there is no ordered preparation path yet
  (stream-ordered copy into owned host validation storage, wait, retain).
  The device kernels receive their scales through the runtime's own pinned
  upload on the backend's stream 0, counted in `payload_bytes_transferred`.
- Prefold: `dispatch::prefoldSpecFor(plan)` / `pyreloc.typed_prefold_spec`
  answers whether a typed program is exactly the S8 quantize the existing
  prefolder implements (`s8_gather_quant` when source and destination strides
  differ, `s8_quant_pack` when they agree; per tensor or channel = the
  coalesced outer axis, which must be a bare result dimension; no pads;
  rank ≥ 2 after coalescing; packed destination) and returns the reciprocal
  scales formed from the declared scales. The binder coalesces an identity
  layout to one axis, so `s8_quant_pack` stays out of reach of a compiled
  identity artifact (T4's recorded handoff fact) until a channel-preserving
  plan exists. Everything else is
  `prefold_unavailable`, and an f32 weight is never quantized to reach the
  prefolder. `prefold::prefoldArtifact` now has an overload taking a
  `std::shared_ptr<CopyBackend>` that the artifact keeps alive until it has
  freed its staging (`PrefoldArtifact::ownsBackend`).
- **T4's freshness key** for a prepared typed artifact must cover: the
  program/artifact identity (plan bytes digest, wire version), the bound
  shape and channel mapping (symbol values), the weight identity, storage
  and version, every parameter identity **and value** (or version), dtype and
  device, and any execution-affecting configuration (policy, calibration
  identity, selected row). Mutation, replacement, `load_state_dict` or close
  require re-preparation or fallback. R3 introduces no second weight cache.

## Evidence

- `libreloc/test/TypedExecuteTest.cpp`: C1 witness bits for every stage,
  pad order, channel selection under a channel-moving layout and under
  equal-sized axes, resumption from an intermediate wire, rejections.
- `libreloc/test/DispatchTest.cpp`: capability rows per program/direction/
  device, host-to-host forced baseline in both directions with reports,
  policy translation with a synthetic calibration (B at small sizes, A at
  large, fallback when the advised class has no row), view/program
  rejections, backend failure propagation, prefold spec; `CudaDispatch.*`
  runs every eligible H2D and D2H row on the GPU against the reference.
- `libreloc/python/tests/test_typed_dispatch.py` (Torch-free, real exporter,
  NumPy oracle) and `torch_frontend/test_dispatch.py` (bridge; `gpu` rows).


## Transfer overhead controls

Eligible single-stage FP32 to FP16 conversions use the existing SIMD converter
on contiguous innermost runs. The outer traversal still performs the layout
change and padding; unaligned runs, strided innermost axes, and multiple stages
keep the scalar path. `execute_typed_transfer` defaults to the thread count used
at preparation. Frontend `transfer_options` are also passed to typed execution.

`TransferResources` now also owns one exclusive typed CUDA context. Frontend
`AUTO` creates it lazily. Direct callers opt in explicitly:

```python
with TransferResources(max_typed_retained_bytes=64 << 20) as resources:
    for source, parameters in inputs:
        request = prepare_typed_transfer(compiled, source, "cuda:0",
                                         parameters=parameters)
        output = execute_typed_transfer(request, resources=resources).tensor
```

Each call receives a fresh output and a fresh single-use request. Device scratch,
host scratch, streams, and workers may survive between calls. Large scratch
allocations receive 12.5% growth headroom, rounded to 256 KiB, within the
configured retention and live-byte limits; this does not change wire bytes. Every input and
parameter upload is refreshed. No scratch allocation is recycled until all work
in that dispatch has completed. CPU affinity, device, stream count, or worker
count changes retire the context. Native kernel launches select the backend's
device and restore the caller's current device on exit. Concurrent typed calls through one owner
serialize; separate owners allow independent execution.

The existing layout limits remain unchanged. Typed limits are **additional,
separate budgets**: `max_typed_retained_bytes=64 MiB` bounds host plus device
scratch between calls; `max_typed_live_bytes=0` means no extra live-byte cap
(set a positive value to enforce one); `max_typed_background_workers=64` and
`max_typed_streams=8` bound execution resources. Above-retention-budget scratch
is temporary. The layout cache's context counts and admission timeout do not
apply to this single typed context. Inspect `resources.stats()["typed"]` for
allocation counts, retained bytes, hits, workers and streams. `clear()` and
`close()` drain both resource families. Unknown completion quarantines scratch
and tensor owners and permanently disables that typed owner; fork-inherited
owners reject use before entering inherited locks or CUDA.

Dense typed H2D buffers upload directly from their current host allocation. The
blocking call keeps source/output owners alive through completion. This removes
Sym's extra host memcpy; CUDA may still stage pageable memory internally.
`direct_dense_upload=False` retains the staged path for controlled comparisons.
Layout-only transpose/gather transfers retain the chunked CPU/PCIe pipeline.
This change does not add CPU-stage/DMA overlap to the whole-buffer typed CPU
reference path.

Compiled artifacts cache immutable decoded plans and at most 32 validated source
and destination metadata descriptors. Changed descriptors still run all guards;
source storage and parameter values are rechecked before execution. Typed stage
arithmetic is prepared once per invocation and shared by capability, selection,
and request construction. No successful invocation's tensor data or executable
request enters these caches.

`pinning="auto"` is the frontend default; `"pinned"` and `"pageable"` force the
allocation policy. `min_pinned_bytes=None` is the default: auto uses pageable
staging until a threshold has been explicitly configured for the deployment.
No hardware-independent threshold or machine detection is implied. An explicit
threshold is the caller's calibration choice for its device, direction, layout,
thread/NUMA placement and reuse pattern. Auto also uses pageable staging for ephemeral calls and allocations
that cannot be retained. For retained layout staging it pins when actual wire
bytes are at least an explicitly configured `min_pinned_bytes`, independently of rounded
slot capacity or buffer count. H2D uses result bytes; D2H uses source reach. Typed
scratch uses each allocation's bytes; small scale uploads are classified
separately from weights. An existing dense input uploads directly without being
registered or copied just to satisfy the pinning setting.

The initial threshold was checked with end-to-end transpose transfers on the
EPYC 7351 / RTX 2080 Ti. Retained pinned staging won at large sizes; repeated cold
pinned allocations lost. The first retained allocation still pays its setup cost,
so a size threshold is not a guarantee of benefit for every call. Direction,
layout, expected reuse, host-memory pressure, and device-specific calibration
belong in the subsequent cost model. Pageable CUDA copies can block internally;
selecting pageable staging does not promise CPU/DMA overlap.

Managed layout requests expose `request.staging` after execution; typed calls
also include `staging` in `DispatchResult.report`. Each scalar-only record has
`policy`, `memory_kind`, `wire_bytes`, `staging_capacity_bytes`, `buffer_count`,
`min_pinned_bytes`, `reason`, `retention_eligible`, and `reused`. A layout record
describes its whole staging ring; typed records describe individual host
allocations, including parameter uploads. `wire_bytes` controls selection;
capacity includes rounding/headroom. Direct uploads that need no Sym staging
produce no allocation record. Capacity zero means allocation was not observed
(e.g. a rejected/failed allocation or legacy raw-pointer execution).

`reason` is one of `forced_pinned`, `forced_pageable`, `unconfigured_threshold`,
`ephemeral_staging`, `below_threshold`, `configured_size_gate`, or `host_backend`.
Retention eligibility means the allocation can fit the retention budget with
currently busy scratch; it does not promise another call or a cache hit. Typed
scratch checks aggregate busy capacity, including device scratch, before making
this decision. Reports are request-local, hold no tensors and cannot be read
while native execution is in progress. Frontend `stats()` aggregates successful
calls under `staging_decisions` and `staging_reuse` without keeping reports alive.

The previously measured 8 MiB threshold is an example configuration for the
EPYC 7351 / RTX 2080 Ti workload profile, not a library default:

```python
# Enable only after measuring this deployment's direction/layout/reuse profile.
transfer_options = {"pinning": "auto", "min_pinned_bytes": 8 << 20}
```

Without that explicit configuration, unknown deployments use pageable staging.
The low-level C++ `TransferOptions.pinning` legacy default remains `Pinned`.

Measured scope, cold/warm results and reproduction commands are in
[pinning qualification](pinning-qualification.md). The proposed adaptive
extension is described in [the pinning cost-model design](pinning-cost-model.md);
that model is not implemented by the initial size gate.

For explicitly owned, reusable INT8 inference checkpoints, see
[prepared wire weights](prepared-wire-weights.md). This path preserves the
compact wire dtype and requires explicit re-preparation after checkpoint changes.
