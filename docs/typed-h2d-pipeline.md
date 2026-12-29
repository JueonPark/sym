# Typed CPU transforms with chunked H2D

Individual `cpu_reference` H2D transfers and `cpu_stages_cuda_stages@k`
transfers produce wire-format chunks directly into a retained staging ring.
After the workers finish chunk n, the driver submits its copy and starts the
next CPU transform. A slot's previous copy event must complete before any
worker overwrites that slot. The call returns only after its work completes.

The CPU/GPU split still retains a device wire tensor and launches its remaining
GPU stages after all chunks arrive. This change overlaps CPU transformation
with DMA; it does not pipeline the remaining GPU kernels.

```python
from reloc_torch import TransferResources, dispatch

with TransferResources(max_typed_retained_bytes=64 << 20,
                       max_typed_live_bytes=64 << 20) as resources:
    request = dispatch.prepare_typed_transfer(
        compiled, source, "cuda:0", implementation="cpu_reference", threads=8)
    result = dispatch.execute_typed_transfer(
        request, resources=resources, gather_threads=8,
        pinning="pinned", n_buffers=2, n_streams=1)
```

`TransferResources` retains the staging allocations and worker pool across
calls. Pinning allocation cost remains inside the first completed call. With
no owner, staging is ephemeral. All native scratch allocations, including the
device wire tensor for a split, count against the owner's live/retained limits.
Outputs are separately owned Torch allocations and never alias staging.

## Configuration and controls

- `pipeline=True` is the default for individual typed transfers.
  `pipeline=False` retains the previous whole-host-buffer path for comparisons.
- `chunk_size=None` stages wire payloads up to 4 MiB in one buffer.
  For pad-free layouts with multiple workers, eligible chunks can stream
  from this buffer as their rows become ready. Larger payloads
  target 32 chunks, clamped to 1–64 MiB per chunk. An explicit positive byte
  target overrides this heuristic, including for small transfers. Whole
  physical outer rows are indivisible; an individual row can exceed the target.
- Typed Python dispatch defaults to two buffers; layout-only defaults are
  unchanged. `n_buffers=1` uses exactly the same chunk schedule and worker/pinning
  configuration, but waits for each copy before producing the next chunk. Four
  buffers are supported, but were not faster consistently in qualification.
  Raw C++ callers set `TransferOptions.nBuffers` explicitly (its shared default
  remains four).
- `gather_threads` or a supplied pool controls CPU parallelism. This change
  does not increase the caller's worker budget. The qualification uses eight
  CPU threads and one copy stream; those are measured settings, not universal
  performance guarantees.
- Existing pinning policy applies to each ring allocation. `pinning="auto"`
  without `min_pinned_bytes` remains pageable. A calibrated/configured threshold
  must fit the actual chunk size and the owner's retention budget to select
  pinned memory. Pageable copies need not overlap CPU work with DMA; smaller
  host working sets can still change their completed latency.

The direct typed API accepts `pipeline` and `chunk_size`. Compiled FX callers
can use [IndexedH2DPolicy](torch-support.md#scheduling-blocking-indexed-h2d-transfers)
to control blocking indexed uploads separately.

## Inspecting indexed schedules

For a single prepared indexed CUDA upload, set
`TransferOptions::reportIndexedSchedules` on a blocking `dispatch::Resources`
call or pass `report_indexed_schedules=True` to the native Python binding.
Keep `direct_dense_upload=True` so whole staging uses one copy. For example,
given a fresh native request, its tensor owners and a `TransferResources`
instance, inspect the alternatives during the same call that executes it.

```python
report = pyreloc.execute_dispatch(
    request, resources=resources.native_typed, owners=((features, ids), out),
    caller_stream=torch.cuda.current_stream(out.device).cuda_stream,
    gather_threads=8, n_streams=1, n_buffers=2, pinning="pinned",
    report_indexed_schedules=True,
)
current, *alternatives = report["indexed_schedules"]
for option in alternatives:
    if not option["exclusion"]:
        print(option["mode"], option["target_bytes"], option["buffers"])
```

The first entry describes the configured schedule. The remaining entries
are unranked controls. They include whole staging, streaming and one- or
two-slot rings with 1, 2, 4 and 8 MiB targets, subject to the buffer count.
A live limit below 1 MiB adds a smaller target. Candidates use the same
physical rows as `planChunks`. Only execution expands the individual windows.
The probe runs after worker and stream admission under the context lease.
It uses metadata copies and allocates no candidate staging buffers.

- `chunk_bytes` and `tail_bytes` count wire bytes. `streams` counts queues
  used by that schedule. A streamed upload uses one queue and stages the
  full wire, even when the copy chunks are small.
- `pinned_bytes` and `pageable_bytes` count slot capacity including growth
  and reuse. `peak_live_bytes` and `retained_bytes` include other scratch in
  this context during and after a successful call. A zero retained limit
  allows ephemeral buffers. A zero live limit leaves the live budget uncapped.
- An empty `exclusion` means the schedule fits the admitted resources.
  `live_limit` and `overflow` stop the simulation at the first rejected slot.
  `workers`, `streams`, `padding`, `stream_limit`, `single_chunk` and
  `non_partitionable` explain other exclusions. External allocation and
  device failures remain possible.

Reporting leaves the requested execution unchanged. A rejected allocation
still raises the original error. Inspect `request.report["indexed_schedules"]`
after a scratch failure. The runtime never retries a different schedule
after launch. Leave reporting off for timing runs.

### GraphSAGE staging budgets

Use **32 MiB per context** as the reference for comparing schedules. Sweep
4, 8, 9, 18, 32 and 64 MiB separately for pinned and pageable staging.
Set the live and retained limits to the same value for each run. The owner
divides both limits among its contexts, so two contexts at 32 MiB each
need 64 MiB for each owner limit. These are evaluation settings. The runtime
continues to honor caller limits.

| Per-context budget | What the four GraphSAGE batches exercise |
| --- | --- |
| 4 MiB | One row-aligned 4 MiB slot without growth |
| 8 MiB | The first 4 MiB slot grows to 4.5 MiB, leaving too little for the second |
| 9 MiB | Two grown 4 MiB slots fit |
| 18 MiB | Two grown 8 MiB slots fit, whole staging exceeds the limit |
| 32 MiB | All fixed ring controls and whole staging fit individually |
| 64 MiB | A whole upload can retain the idle 8 MiB ring for reuse |

For batch 0, 122,177 FP16 rows of 100 values produce 24,435,400 wire
bytes. After growth, the whole buffer takes 26.25 MiB. Switching from
the two-slot 8 MiB ring to whole staging retains 26.25 MiB at the 32 MiB
limit and 44.25 MiB at the 64 MiB limit. The largest batch uses 28.75 MiB
for the whole buffer. See the [CUDA allocation checks](../libreloc/python/tests/torch_frontend/test_index_select.py)
and [native schedule tests](../libreloc/test/IndexedScheduleTest.cpp).

Retention can change feasibility even at a fixed live limit. With retention
disabled, two 4,194,200-byte slots fit in 8 MiB because neither grows.

## Automatic indexed uploads

For blocking indexed uploads, call `program.execute(features, ids, auto_schedule=True)`
on a `FastTransfers.indexed` program or set `auto_indexed_h2d=True` on
`pyreloc.execute_dispatch` with owners. C++ callers use
`TransferOptions::autoIndexedH2D` on `dispatch::Resources`. The default
remains the legacy schedule. Explicit whole staging or a fixed chunk target
always wins. The buffer count bounds candidate rings. The selector uses
only the current wire, admitted workers and streams, the leased arena and
optional calibration. It never retries after launch.

The selector ranks feasible plans in enumeration order, preserving the
incumbent on ties. It charges one producer dispatch per ring chunk or one
for a whole or streamed wire. One-slot rings and pageable staging receive
no overlap credit. For pinned streaming or a multi-slot ring, fill the
first chunk, advance each full period at the slower of producer plus
submission and copy, overlap the last full copy with tail production and
submission, then drain the tail copy. This treats copy streams as sharing
one link. The estimates exclude index binding, allocation, decision and
consumer costs. Compare measured end-to-end latency separately.

`program.last_schedule` holds the most recent blocking auto result. The
native report calls it `indexed_decision`. A reason of `incumbent_excluded`
means a resource constraint ruled out the configured schedule. When no
plan fits, the original dispatch retains its error and completion behavior.
For failed native calls inspect `request.report`. The estimated `copy_us`
is total copy work. Adding it to `estimate_us` would count copies twice.

Use a machine-matched `pyreloc.load_calibration` object as `calibration`
on the fast program or `indexed_calibration` on native dispatch. The optional
v0 keys below use pinned staging and eight threads as examples. Substitute
`pageable` and the actual thread count as appropriate.

| Key | Meaning | Uncalibrated ranking assumption |
| --- | --- | --- |
| `indexed.pinned.t8.producer_gbps` | Fused host output in decimal GB/s | 1 per thread, capped at 8 |
| `indexed.pinned.t8.dispatch_us` | Worker setup per producer dispatch | 35 for multiple threads, 0 for one |
| `indexed.pinned.submit_us` | Per-copy host submission | 5 |
| `indexed.pinned.h2d_gbps` | Effective H2D rate | 20 pinned, 10 pageable |

Pinned transfers also accept `pcie.h2d_gbps` when their indexed rate is
missing. Mixed rings use the conservative pageable model. Supply rates
matched to the operation and machine. The runtime labels predictions
`calibrated`, `partial_calibration` or `heuristic` according to coverage.
These assumptions are provisional. They make no guarantee of a speedup.

## Semantics and fallback

Chunks cover disjoint, contiguous physical destination row windows, including
padding. CPU execution rebases writes to each local allocation while retaining
global output coordinates for per-channel parameters. Pad fills are converted
at the selected wire boundary using the same arithmetic as whole execution.
SIMD casts operate on the same valid contiguous runs, including scalar tails.
Parameter snapshots, shape binding and request ownership remain per invocation.

If physical rows cannot be partitioned safely, execution retains the whole
buffer path. Single-chunk schedules also use that path. Transfer groups keep
their existing whole-member staging and shared completion barrier. D2H and
GPU-producing rows are unaffected by this feature.

The report adds `host_pipeline` (`chunked`, `whole_disabled`,
`whole_single_chunk`, `whole_non_partitionable`, `whole_group`, or
`not_applicable`), `host_chunks`, `host_chunk_bytes` (maximum logical slot size)
and `host_buffers`. Actual retained bytes can exceed logical slot bytes because
the arena reserves allocation growth headroom; inspect
`resources.stats()['typed']` and `report['staging']` for capacities and pinning.

Caller-stream ordering precedes private work. On partial failure, pending
copies are drained before scratch or tensor owners are released. If completion
cannot be proven, the arena, every staging allocation, and source/output owners
are quarantined together; the resource owner cannot be reused. No error path
returns partially copied outputs or retries the consumed request.

## Qualification

`test_typed_pipeline.py` exercises exact oracle bytes, shape/value/parameter
changes, padding, per-channel operations, CPU/GPU splits, one/two/four slots,
pinning policies, caller-stream ordering, memory limits and injected copy/event
failures. Native tests check local window bounds and the non-partitionable
fallback against the established whole-buffer oracle.

`bench/issue221/typed_pipeline.py` compares the prior runtime, the whole-buffer
control, identical one/two/four-buffer schedules, eager Torch, Torch with a
retained pinned conversion destination, and Inductor-compiled CPU transforms
followed by the same wire-format upload. Both cast stages in the split case
remain observable; no baseline bypasses intermediate f16 rounding or sends a
different payload. Timings include binding, allocation and completion, but
exclude recipe/Inductor compilation, input changes and correctness checks.

Native NVTX ranges are enabled only with `RELOC_ENABLE_NVTX=ON`. The
`reloc.typed.transform.work` range runs inside each actual CPU worker;
`reloc.typed.fill` covers padding initialization. Their integer payload is the
chunk index. `reloc.typed.h2d.submit` identifies the matching CUDA submission.
`bench/issue221/analyze_trace.py` correlates these ranges with actual GPU memcpy
activities by CUDA correlation ID, unions parallel worker intervals, and
checks overlap against the **next** chunk. A one-buffer trace is the
serialization control. Profiling runs are separate from headline timings.

See the [measurement report](../bench/results/typed-h2d-221/README.md) for
configuration sweeps, independent timing rounds, memory footprints, correlated
overlap evidence and remaining regressions. Raw profiler databases and verbose
test logs are deliberately excluded from the PR.
