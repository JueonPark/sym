# Fast transfers: prepared programs with minimal per-call work

`reloc_torch.fast` is the explicit, low-overhead way to run Sym transfers
from eager PyTorch code. It exists because the general paths (the
`torch.compile` custom op and `dispatch.prepare_typed_transfer`) validate
every call from scratch, which costs several hundred microseconds per
transfer and dominated the model-level comparisons in
[bench/beat_torch](../bench/beat_torch/README.md). The fast lane binds a
recipe to one source shape signature once and then executes each call
through a single native entry point.

## Contract

This is an explicit inference API combining prepared transfer programs,
handwritten fused producer/dequantization kernels and grouped execution.
Its workload speedups do not by themselves establish an AST-folding gain.
The pooled EmbeddingBag producer is synthesized natively, outside the recipe
compiler, and changes the CPU pooling implementation while preserving its math.

Fast custom ops are opaque nodes to Inductor: surrounding compute can be
compiled without a graph break, but Inductor does not fuse through their bodies.
Keep the prepared program and its owner alive while executing a captured graph.
The handle registry holds programs weakly; program collection or owner `close()`
releases the handle. A stale captured handle raises an error at execution.

- A program is bound to a **shape signature** (shape, strides, dtype, device
  type) and, for typed recipes, to **parameter values** snapshotted at
  preparation. Different shapes need different programs; changed parameters
  need a new program. Values are never cached: every call reads the live
  source. Outputs are fresh by default; optional packed arenas recycle storage
  only after all old aliases expire and device work completes.
- The native validator still proves that the declared views fit the plan
  before anything launches; a tensor of another shape, stride or dtype is
  rejected (`ValueError`/`RuntimeError`), never silently reinterpreted.
- Blocking entry points (`execute`, `FastCompletion.wait`) return when the
  transfer completed. Asynchronous ones (`submit`, `FastCompletion.wait_stream`)
  return GPU outputs ordered on the caller's current stream; the completion
  stays registered with its `FastTransfers` owner until the native work is
  done, so dropping it never turns into a host wait. D2H groups always host
  complete. CPU sources and index/offset operands must stay unchanged until
  the completion finished; the owner holds references to them.
- `FastTransfers` owns bounded native resources: `max_scratch_bytes` per
  context, `contexts` independent contexts (each with its own stream and
  scratch share, so that many groups can be in flight), a pinned staging ring
  of `n_buffers` chunk slots for CPU-producing uploads, and `gather_threads`
  workers. `close()` (or the context manager) drains in-flight work.

## Programs

| Constructor | Recipe | Per call |
| --- | --- | --- |
| `typed(recipe, example, parameters=...)` | value transform (cast, dequantize, ...) | `execute(source)` blocking, chunked CPU/DMA pipeline or GPU row |
| `layout(recipe, example)` | layout only (transpose, reshape, pad) | used inside groups; `execute(source)` is a one-item group |
| `indexed(recipe)` | `IndexSelect` (+ cast), H2D | `execute(source, index)` / `submit(source, index)`; indices bind natively from the tensor's memory |
| `pooled(tables, dtype)` | fused `EmbeddingBag(mode="sum")` over several tables + cast + H2D | `execute(indices, offsets)` / `submit(...)`; bit-exact with Torch's sum in index order and IEEE RNE cast |

`submit(items, outputs=None, device_layout=False, ...)` enqueues a list of
`(program, source)` pairs as one native group with one completion barrier.
`device_layout=True` lets float32 layout-only items relocate on the GPU:
items sharing one plan run as a single batched permute kernel, and host
buffers that are adjacent views of one allocation share a single copy.

## Reusable groups and reports

With the native Torch bridge, `FastTransfers` caches up to
`max_prepared_groups=64` structural handles when `prepared_groups=True`.
Each handle retains immutable programs and at most `contexts` native slots.
An explicit handle avoids implicit cache lookup:

```python
with owner.prepare_group([program_a, program_b]) as group:
    completion = group.submit([source_a, source_b])
    outputs = completion.wait()
    # After completion, input values or storage addresses may change.
    next_outputs = group.submit([source_a, source_b]).wait()
    # outputs still contains the first request's values.
```

Registration binds the ordered programs once. The [group specification](../libreloc/include/reloc/bind/DispatchGroup.h)
owns concrete layouts, required spans, selected steps and initial report
fields. It holds no live storage, streams, scratch leases or completions.
Each [execution slot](../libreloc/src/runtime/DispatchGroup.cpp) materializes
the existing executor's request objects once, including its own program
copies, views and mutable reports. A second in-flight call can use another
slot sharing the same specification.

On first use and every reuse, the [Torch bridge](../libreloc/python/TorchBinding.h)
checks the actual tensor class, shape, strides, dtype, device and view flags.
[Storage checks](../libreloc/include/reloc/runtime/Storage.h) validate each
address, offset and capacity against the bound span and reject overlapping
writes before the executor updates any slot. A compact executor can require
zero offset with `OffsetPolicy::Zero`. Group offsets may change when the
view still fits its allocation. Invalid binding leaves a slot reusable.
Execution failure permanently discards that slot. Pending slots finish
before reuse.
Output tensors remain fresh unless valid `outputs=` are supplied. Keep inputs
unchanged until transfer completion, including when using `wait_stream()`.

Implicit handles use the ordered program identities as their key inside one
owner. These fix the plans, signatures, device, selected rows and revisions.
Stream and scheduling options are supplied at launch. For symbolic graphs,
[automatic execution](automatic-prepared-execution.md) bounds the number
of concrete specializations per owner. Each resident group binds once.

After replacement, `FastWeights` invalidates handles for the old snapshot
program on its next lookup. In-flight requests retain their old values
and parameters. Explicit handles
retain their chosen program revisions until close. Structural handles, shape
specializations, and compact weight snapshots have separate lifetimes.
Eviction and close drain active transfers and preserve returned outputs.
Owner locking serializes structural state changes and completion accounting;
native contexts continue to govern transfer overlap. Forked use is rejected
before touching inherited locks.

For opt-in output packing, bounded lifetime reuse, subgroup staging and physical
capacity estimates, see [budgeted transfer memory](budgeted-transfer-memory.md).
`FastTransfers(output_arena=...)` applies to automatically allocated groups;
`FastWeights(output_arena=..., max_group_members=..., max_prefetch_slots=...)`
can scope the policy to weights while sharing the native owner with KV work.
Both borrow their arena. An output's final alias, rather than transfer
completion, determines when its storage may be recycled.

`report_mode="native"` folds aggregate counters in C++ and materializes the
existing detailed schema only when `completion.report` is accessed after
completion has been finalized by `done()` or a wait. Reports remain valid
after slot reuse and owner close; modifying a returned dictionary does not
change subsequent reports. `stats()` includes `prepared_groups` counters
and `report_materializations`. Under `prepared_groups`, `bindings` counts
successful native registrations, `group_constructions` counts created
slots, `view_descriptors` counts their full views and `rebinds` counts
successful reuse. Metadata counts are distinct from native scratch bytes
and Torch output storage.

`prepared_groups=False` retains per-call group construction, and
`report_mode="eager"` retains eager detailed accounting for comparison.
Indexed/pooled one-shot producers and builds without the native Torch bridge
use the original construction path. Explicit preparation requires the bridge.
See [issue 264's matched qualification](../bench/issue264/README.md) for costs,
retention, and workload-dependent performance.

## Conveniences

- `KVCacheSwap(owner, heads, head_dim)`: `evict(caches)` moves `[H, S, Dh]`
  GPU caches to `[S, H, Dh]` pinned CPU tensors (views of one block) in one
  group; `restore(stored)` brings them back asynchronously.
- `FastWeights(owner, PreparedWireWeights)`: grouped loads and a
  `prefetch(name_groups, slots=2)` window over prepared INT8 snapshots.
  `PreparedWireWeights(dtype="float16")` prepares the C1 chain dequantize
  then `ieee_rne` (two roundings, one fused device kernel), so the loaded
  weights arrive in the model's half precision. `KVCacheSwap(dtype="float16")`
  (or `"bfloat16"`, even head dimension) moves 16-bit caches as float32 pairs
  through the same batched layout kernel and hands back the original dtype. The
  window opens with one submission so that its DMA starts before the next is
  prepared, keeps `slots` groups in flight, and performs any slot wait at
  the start of the next iteration rather than between handing out a group
  and its first use.
- `FastPrefetch(owner, groups, slots)`: the same window over arbitrary
  group item lists.

## Inside `torch.compile`

A prepared program is also a `torch.compile` primitive. `TypedProgram.op(source)`
(H2D programs), `IndexedProgram.op(source, index)` and
`PooledProgram.op(indices, offsets)` call the functional custom ops
`reloc_torch::fast_typed`, `reloc_torch::fast_indexed` and
`reloc_torch::fast_pooled` (`reloc_torch.fast_ops`). Each op carries the
program handle and the output metadata as explicit arguments:

- the **fake kernel** returns `empty_strided` of the program's destination
  descriptor and never consults the registry, so Dynamo captures the call as
  one opaque node (`fullgraph=True` holds, no graph break) and Inductor
  schedules the surrounding compute around it as a fallback kernel; the
  indexed op derives its row count from the index tensor (`SymInt`-capable
  under dynamic shapes), the trailing extents are the recipe's constants;
- the **real kernel** runs `execute` (typed, indexed) or
  `submit(...).wait_stream()` (pooled: the output is ordered on the caller's
  current stream and the DMA tail overlaps the compute that follows), then
  verifies the produced metadata against the declared one;
- handles are registered when the program is prepared (never inside a
  trace) and die with the program or its `FastTransfers` owner; a graph that
  still carries one fails with `unknown or closed` instead of fabricating
  output. Autograd is rejected like the other `reloc_torch` ops.

What is **not** an op: `FastPrefetch`, `FastWeights.prefetch` and
`KVCacheSwap` carry completions across calls, so they sit between compiled
regions, where the Torch controls keep their own prefetch queues.

Per-call cost of the entry points (`bench/beat_torch/op_overhead.py`,
microseconds, median of 200 completed calls, EPYC 7351 + RTX 2080 Ti):

| Transfer | `execute` | `op` eager | `op` inside a compiled region | previous generic route (`RelocBackend` custom op) | eager Torch |
| --- | ---: | ---: | ---: | ---: | ---: |
| typed 26×16×64 f32 → [16, 26, 64] f16 (106 KB) | 128 | 204 | 294 | 489 | 85 |
| gather 256 rows × 128 f32 → f16 (64 KB) | 154 | 225 | 339 | 618 | 79 |

The dispatcher wrapper adds about 70 µs to an eager op call and the
compiled-function call another 90–115 µs; the generic route's per-call
rebinding and descriptor rebuild (260–360 µs) are gone. At these sizes eager
Torch is faster than any Sym entry point; the fast lane pays off once a
transfer is large enough for the chunked pipeline or the fused producer to
matter (bench/beat_torch).

## Attribution knobs and kernel-only entry points

For the ablation in [bench/beat_torch](../bench/beat_torch/README.md#ablation-kernels-versus-planruntime)
the runtime exposes switches that turn one optimization off without changing
any result (every disabled path is the bit-identical reference the
optimization replaced): `pyreloc.set_ablation(name, enabled)` /
`pyreloc.ablations()`, or `RELOC_ABLATE="name,..."` in the environment at
startup. Knobs: `scalar_dequant` (the one-element-per-thread dequantize
kernel instead of the `char4`/`float4` one). `IndexedProgram.execute` and
`PooledProgram.execute` take `pipeline=False` (gather the whole wire, then
one copy; no chunk overlap).

The libtorch helper also exposes the fast lane's kernels on plain tensors,
without plans, dispatch or pipeline, so that a Torch program can move the
bytes itself: `pooled_bags(tables, indices, offsets, out, threads)` (the fused
EmbeddingBag-sum producer into a host tensor), `gather_rows(plan, symbols,
source, index, out, threads)` (the fused row gather + cast of an
`index_select` recipe into a host tensor) and `dequant_s8_f32(q, scale, out,
stream)` (the per-channel dequantize kernel on a CUDA stream handle). They
exist for attribution measurements, not as a public transfer API.

## Build options

`RELOC_ENABLE_TORCH_EXT=ON` builds `pyreloc._pyreloc_torch`, a small
libtorch-linked helper that reads tensor metadata directly (storage base and
capacity, offset, sizes, strides, dtype) and builds the native requests in
one call. It binds the module to the configured Torch; wheels and Torch-free
installs omit it, and the fast lane falls back to the pure-Python descriptor
path. The helper must be compiled against the project's pybind11 (the one
`_pyreloc` uses), not Torch's bundled copy, so that both modules share one
type registry.

## Native additions behind the fast lane

- Typed host windows use a 64 KiB per-worker floor (the layout pipeline's
  1 MiB floor left most of a retained pool idle on 1 MiB chunks) and prefetch
  upcoming rows of an indexed gather.
- `TransferOptions.deviceLayout` and the batched `relocateBatchF32` kernel
  (grouped float32 layout items on the device).
- `HostKernel::StridedRuns`: rank-3 pad-free layouts with unit inner strides
  run as SIMD inner runs iterated so the source streams sequentially.
- `dispatch::preparePooledBags`: the fused embedding-bag producer (AVX2
  sums in index order, range-checked indices, f16 cast), executed through the
  ordinary chunked `cpu_reference` upload.
- Asynchronous groups can upload CPU-stage members through the chunk ring
  without draining it (`chunked_members`); the group's completion event
  covers every chunk.
- Pad-free wires of at most 4 MiB stream through one worker dispatch
  (`host_pipeline = "streamed"`): the whole wire is staged at once, rows are
  partitioned once across the pool, and the worker that finishes a chunk's
  last rows enqueues that chunk's copy, so small transfers overlap their CPU
  work with DMA without a per-chunk barrier or slot wait.
- The indexed gather prefetches 32 rows ahead (`RELOC_INDEXED_PREFETCH`
  overrides the distance for experiments); with the libtorch helper one call
  (`index_select_request`) binds the live indices, prepares the program and
  selects the row straight from the tensors.
- `GatherPool` schedules sub-range *p* on worker *p* (range 0 on the caller),
  so repeated dispatches with the same partition find a worker's rows in its
  own L2, like an OpenMP static schedule.
- `bindIndexed` over a caller-owned span (`bind_indexed_from_pointer`).
- A vectorized per-channel dequantize kernel (`char4` → `float4`, one scale
  per quad) with bit-identical results.

## Layerwise KV offload

`KVCacheSwap.layerwise` opens one append-only inference request. It accepts
one ready, immutable, contiguous pinned CPU prefix in
`[2 * layers, sequence, heads, head_dim]` order, alternating K and V. Use
the swap's dtype. Keep the prefix and its storage unchanged until close.
The existing `restore`, `restore_wire` and `evict` paths keep their contracts.

```python
# Each decoder step supplies one [heads, tokens, head_dim] pair per layer.
with swap.layerwise(prefix, group_layers=3, max_new_tokens=64) as request:
    for tokens, projections in steps:
        with request.step(tokens):
            for layer, (key, value) in enumerate(projections):
                k, v = request.update(layer, key, value)
                attend(layer, k, v)
```

Call every layer exactly once in ascending order on the step's thread and
current CUDA stream. Order producers on that stream before `update`.
Each call returns fresh head-major tensors including the new rows. They can
be held across steps and slot reuse. Apply normal Torch stream dependencies
when passing them to another stream. `request.length` advances on successful
step exit. A step may use a different stream from its predecessor.

The group width must divide the layer count. The request allocates one or
two GPU slots, starts the next upload on a side stream and waits for each
group just before use. Once both new tensors are assembled, a stream wait
orders the group's writeback and subsequent slot reuse. The pinned journal
holds only appended rows. The next step reloads both the original prefix
and the populated journal. Set `prefetch=False` for the same transfers on
the caller stream. Call `drain()` for host completion. Context exit closes
the request and releases scratch. A cancelled or failed step invalidates
the request and drains outstanding work without replay.

`max_new_tokens` includes the first suffix. The per-request pinned limit
(`max_pinned_bytes`, default 4 GiB) charges the entire prefix storage plus
the journal. Explicit device slots must fit
`owner.contexts * owner.max_scratch_bytes`. The limits exclude caller-held
attention outputs, allocator reservations and other requests. Check
`request.stats()` for declared bytes, copy counts, traffic and completed
steps. See the [Qwen example and matched controls](../bench/issue249/README.md).
