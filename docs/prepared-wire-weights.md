# Prepared compact weight snapshots (#224)

`PreparedWireWeights` owns an inference checkpoint in the final INT8 wire
layout. A dense CPU `q[in, out]` and FP32 `scale[out]` become one private INT8
`[out, in]` allocation and immutable native scale metadata. Loads upload INT8
and by default dequantize into fresh contiguous FP32 `[out, in]` outputs. Arithmetic is
exactly `float32(q) * scale`, with zero point zero and output channel axis zero.
With `dtype="float16"`, the fused device kernel casts that FP32 product to FP16.

```python
from reloc_torch import PreparedWireWeights

with PreparedWireWeights("cuda:0", max_prepared_bytes=512 << 20,
                         max_pinned_bytes=256 << 20) as weights:
    weights.prepare("layer0.up", q, scale)  # ready, stable CPU inputs during this call
    up = weights.load("layer0.up")         # completed, fresh GPU tensor
    # Group and prefetch at the model's existing consumer boundaries:
    with weights.prefetch([["layer0.up"], ["layer0.up"]]) as window:
        for (up,) in window:
            consume(up)                   # enqueue use before advancing the iterator
```

`prepare()` performs one offline Torch CPU transpose/copy and binds the
compiler-produced identity/dequantization recipe. It obeys the caller's Torch
CPU thread setting. The symbolic recipe compiles once per owner. This is
explicit value preparation; it does not claim that symbolic compilation alone
folds checkpoint values. Warm loads never scan the original weights or scales.
They check live tensor metadata and storage against the bound specifications.
The native `cpu_stages_cuda_stages@0` row now uploads identity-layout inputs
without a second host gather/staging copy; its report says `direct_dense` and
zero host transformation bytes. Other layouts and nonzero stage boundaries
retain their existing transformations.

## Reusing an ordered group

Use `prepare_group` for a stable set of 1–256 names. It captures the current
revisions in order, including duplicates and bound scales. A scale-only
replacement is a new revision. This example assumes room for both snapshots.

```python
with PreparedWireWeights("cuda:0", dtype="float16") as weights:
    v1 = weights.prepare("up", q, scale)
    with weights.prepare_group(["up"]) as fixed:
        assert fixed.revisions == (v1["revision"],)
        weights.prepare("up", q, scale * 2)
        with fixed.submit() as pending:
            original = pending.wait()       # captured scale
        current = weights.load_many(["up"]) # doubled scale
        with fixed.submit() as pending:
            again = pending.wait()          # fresh output, captured scale
```

`submit(names)`, `load_many(names)` and each step of `prefetch(groups)` resolve
current revisions under the publication lock. A bounded LRU keeps 16 ordered
groups by default. Successful replacement or invalidation drops every cached
group containing the name. Set `max_prepared_groups=0` for one-shot submission
of changing groups. Without the optional Torch extension, even explicit
handles use the one-shot path with captured snapshots (`fixed.native == False`).
Unsupported live inputs and custom layouts belong on the general transfer
path. Binding and execution errors propagate without fallback or retry.

Explicit handles own their binder separately. Closing a handle releases its
reference while pending work keeps its revision. Close completions even after
`wait()`. A queue slot, its output reservation and the checked native request
remain busy through consumer retirement. `wait_stream()` records consumer
use. Call `release()` after enqueueing the last consumer and `close()` to drain.
All paths share the owner's in-flight, output and scratch limits. A full queue
raises `BufferError`. Prefetch can first retire its own oldest completion.
Owner close invalidates group handles and drains the queue.

`fixed.stats()` counts registrations, request constructions, full views and
rebinds. A new concurrent submission may build another request, up to
`max_in_flight`. Warm slots rebind live storage and allocate fresh outputs.
`wait()` returns a per-call immutable report. The snapshot byte budget below
excludes native plan and scale copies in each binder and slot. Bound this
overhead with the cache limit, group size, queue depth and number of explicit
handles. Release unused handles, especially for large channel counts.

## Freshness and lifetime

This is a snapshot, not a live module-slot cache. After `prepare()` returns,
mutation (including `.data` and NumPy aliases), parameter/buffer replacement,
`load_state_dict`, changed scale values, and changes to tied weights do not
change that snapshot. Call `prepare(name, new_q, new_scale)` explicitly to
publish the new revision. Inputs must remain ready and stable during preparation.
CPU FP32 scales requiring gradients and unsupported representations are rejected.
Preparation failure leaves the previous revision accessible.

Replacement reserves old plus new storage before publishing. `invalidate(name)`
removes future lookup, while already submitted work retains its revision.
`invalidate()` removes all names. `submit(names)` exposes completion handles;
`load_many(names)` returns a completed `GroupResult` with transfer byte counts.
`prefetch()` resolves names when submitting each group, so updates between groups
can change later revisions. Use explicit context managers, including early exit.
Close rejects new work, drains outstanding transfers/consumers and clears entries.
Unknown CUDA completion quarantines buffers and keeps their budget charges.

`describe()` returns immutable scalar metadata with no writable CPU tensor alias.
For compatibility, `fast_entries(names)` exports each native template with a
caller-owned, independent copy of the packed INT8 tensor. Pinning matches the
snapshot. Exporting copies the full payload and charges memory to the caller
outside the snapshot budget. Use `FastWeights` or `submit` for repeated
transfers. They reuse the private packed allocation without a copy or value scan.

GPU outputs are fresh; modifying one does not corrupt the checkpoint. Outputs
retained after their completion closes are caller-owned outside the queue budget.

## Storage and wire accounting

For `q[I,O]`, each load carries **I×O INT8 bytes + 4×O scale bytes**, and produces
4×I×O FP32 bytes. Equally prepacked Torch carries the same payload. Scale uploads
can be reused within a group by the existing runtime; report actual parameter
uploads separately. No 4× reduction relative to INT8 Torch is claimed.

`max_prepared_bytes` charges I×O + 8×O + 4 per live revision: INT8 storage,
the bound plan and arithmetic scale copies, and the scalar zero point.
`max_pinned_bytes` charges I×O when `pin_memory=True`. `max_entries` also counts
retired revisions. Replacing an entry at capacity may require invalidating it
and closing its outstanding handles first. The default limits are 1 GiB prepared,
1 GiB pinned, and 4,096 revisions. Stats include live/peak charges and queue counters.

Binding temporarily copies O(O) parameter bytes; Python/native plan metadata and
allocator caches are additional overhead. Limits describe live owned payload,
not process RSS. The queue separately bounds retained/live transfer scratch
(default 64 MiB), output reservations (128 MiB), and outstanding groups (two).
Its staging, including parameter staging, can add pinned bytes up to its scratch
cap. Preparation can run without CUDA using `pin_memory=False`; loading requires
CUDA. Owners are process-local and reject use after fork.

## Existing APIs

`prepare_weights(..., stable=True)` follows live module slots and checks a full
byte snapshot on every reuse. That is necessary for its existing mutation
contract, including aliases that evade Torch's version counter. It is unchanged.
The older `prefold_s8_image` bridge explicitly quantizes FP32 into INT8 and returns
an image; its automatic typed frontend capability is still gated. Native typed
prefold supports checked quantization, but does not implement this owned,
pretransposed INT8 checkpoint lifecycle. The [older V4 measurements](v4-prefold.md)
are not evidence for this API.

## Measurement protocol

[prepared_wire.py](../bench/issue224/prepared_wire.py) fixes the matrix regimes
before measurement: `[256,1024]`, `[1024,4096]`, `[4096,1024]`. It compares raw and
prepacked Sym, Torch eager, and Inductor conversion. All use identical INT8/FP32
semantics, pinned checkpoint inputs, fresh outputs, completed transfers, and
matched 128 MiB output / 64 MiB transfer scratch limits. Inductor compiles the
transfer conversion; model compute remains common Torch eager. It is not a
whole-model `torch.compile` comparison.

Three independent processes rotate path order; each collects 30 warm samples
and five completed total-time samples at reuse counts 1,2,4,8,16,32,64. Total reuse
time includes preparation, each completed load, and invalidation. Separate
series report atomic replacement and invalidate/reprepare costs. Artifact setup,
first preparation, and first completed loads (including first JIT use) remain
separate. Model cases are four-layer GPT decode (four tokens) and top-2 MoE with
one token; checkpoint preparation and first calls are separate from warm model
timing. Source generation/pinning and exact comparisons are outside timing.

First calls are the first per shape/path and can benefit from earlier cases
warming allocators and existing Inductor disk caches. They are not cold-cache
compiler or completely cold-system benchmarks. Matrix measurements host-wait
completion and register each output with the consumer stream before returning;
model measurements use the same lookahead scheduling on every path.

The [correlated DMA trace](../bench/issue224/evidence/wire-trace.json) confirms
weight/scale uploads of 262,144/4,096, 4,194,304/16,384, and 4,194,304/4,096 bytes
for the three matrix shapes, respectively. Each call launches one
`dequantS8F32Kernel`; there is no FP32-expanded weight upload. This trace was
collected separately under competing CPU load and establishes representation
and kernel identity only, not timing or overlap performance.

Measured results, reuse break-even and compact evidence are in the
[qualification report](../bench/issue224/README.md).
