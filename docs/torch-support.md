# Torch transfer inventory, compiler artifacts, guarded replacement, transport and weight lifecycle (T1–T4/R2, issues [#134](https://github.com/JueonPark/sym/issues/134)–[#137](https://github.com/JueonPark/sym/issues/137)/[#146](https://github.com/JueonPark/sym/issues/146))

The combined entry point, examples and CPU/CUDA integration evidence are
[runtime-integration.md](runtime-integration.md) (R4, issue [#148](https://github.com/JueonPark/sym/issues/148)); typed rows
are [typed-relocation-support.md](typed-relocation-support.md).

[Blocking FP16 downloads to bytes](d2h-bytes.md) support CPU-first and
GPU-first conversion in static inference graphs. A verified plan lists
six legal transfer positions for the ordered FP32 conversion.

Layout transfers through `RelocBackend()` now retain staging, streams and
workers by default; explicit `transfer_resources=None` disables reuse. Direct
calls remain ephemeral unless configured. The [resource enablement record](transfer-resource-enablement.md)
links the completed-transfer benchmarks, CPU–PCIe overlap traces and lifecycle
qualification, with hardware/sanitizer limits. Historical T1–T4/R2 evidence and
counts below remain attached to their original revisions.

T1 observes eager dispatch and inventories FX graphs. T2 now imports conservative
layout/transfer regions, preserves symbolic guards, emits reloc IR, and accepts
only artifacts verified through the public `sym-reloc-export` interface. The
accepted artifact is portable: it includes the canonical recipe, plan bytes,
compiler identity, ordered symbols and provenance, constraints, and logical
source/destination rank. It can be rebound from concrete source metadata without
retaining the FX capture or its original callable.

**Execution rows are enabled for blocking, dense, dtype-preserving CPU<->CUDA
transfers** (float32/float16/int8, rank >= 1, zero storage offset, plain
tensors, inference only) captured by `RelocBackend` or intercepted by
`eager_transfers`. R2's storage/stream adapter
([#146](https://github.com/JueonPark/sym/issues/146), `reloc_torch.transport`)
validates tensor storage, orders after the caller's CUDA stream, and executes
the forward relocation through libreloc; the T3 CUDA acceptance suite below
passes against it on real hardware. Everything outside that surface still runs
the original PyTorch operation with a recorded reason.

T2's real CPU tests cover identity, transpose, static merge/split, symbolic
split, constant pad, transpose+pad, float32/float16/int8 exact bytes, compiler
bail, invalid guards, stale/malformed manifests, and fresh-process artifact
reload. An actual captured symbolic FX candidate reuses one artifact at multiple
shapes. Unsupported nodes, noncontiguous roots, mutation, escaping users,
training inputs, and unsupported nonblocking transfers retain their reason-coded original
PyTorch path.

The FX frontend also recognizes `squeeze`, `unsqueeze`, and integer-dimension
`flatten` as reshape recipes ([#210](https://github.com/JueonPark/sym/issues/210)).
Torch functions, Tensor methods, and `aten.squeeze.default/dim/dims`,
`aten.unsqueeze.default`, and `aten.flatten.using_ints` are accepted. Dimensions
must be static integers (or a tuple/list for squeeze); negative dimensions,
dimension-free squeeze, no-op squeeze, and flatten's default/range arguments
retain PyTorch semantics. Named-dimension overloads remain outside the vocabulary.

Singleton insertion/removal preserves the actual strides. Noncontiguous roots,
noncanonical destination strides, empty tensors, scalar inputs/results, mutation,
and escaping intermediate aliases retain the existing exclusions. Flatten may
copy a noncontiguous intermediate, but every recipe still passes the compiler's
fold gate; unsupported transposed-axis merges retain `fold_unsupported` fallback.
A symbolic squeeze is accepted only when the affected extent is a known singleton
or is provably at least two. Non-singleton symbolic extents receive a runtime
`singleton_extent` guard; unresolved rank changes are excluded as
`conditional_squeeze`. These operations extend captured transfer regions; a
standalone view remains a PyTorch operation. No new kernel is required.

`test_view_import.py` covers raw/ATen spellings, exact metadata, negative and tuple
dimensions, alias safety, compiler fallback, native host execution at multiple
symbolic sizes, and GPU-marked H2D/D2H execution with f32/f16/i8 and a fused cast.

`torch.index_select`, `Tensor.index_select`, and `aten.index_select.default`
can start a captured H2D region. The supported case selects dimension 0 (also
`-rank`) from a dense, zero-offset CPU tensor of rank >= 1, using a CPU int32
or int64 vector. The result transfers to CUDA, optionally with one FP32↔FP16
cast; dtype-preserving FP32, FP16 and int8 transfers are also supported.
Selection must be inside the compiled function:

```python
backend = RelocBackend()
def load_features(features, nodes):
    return torch.index_select(features, 0, nodes).to("cuda:0", dtype=torch.float16)
load_features = torch.compile(load_features, backend=backend, dynamic=True)
```

The host executor reads selected rows directly into transfer staging, fusing
the optional cast without allocating a gathered feature tensor. Indices are
snapshotted and bounds-checked before launch; ordering and duplicates are
preserved, including when the selection is longer than the source. Index
values are never cached with the compiled artifact. Symbolic selection length
comes from the index vector, and remaining extents come from the source.
The portable recipe records the physical source, a separate index operand,
and the optional cast. It emits `reloc.index_select` over `!sym.tensor` types;
the compiler folds this into `#reloc.indexed_plan` and exports wire v2 with
a schema-3 manifest. Native decode/bind validates the index dtype, length,
values, output shape and byte footprints before execution. The frontend
binds symbolic dimensions from the appropriate operand rather than fabricating
a gathered source descriptor. Portable `CompiledRecipe` format 3 retains
this contract across save/load; v0/v1 artifacts are unchanged.

When another `index_select` reads the uploaded rows, the importer ends the
indexed region before that GPU lookup. In [GraphSAGE](../bench/issue333/graphsage.py),
Sym selects CPU feature rows by node ID, narrows them to FP16 and uploads
them. Inductor handles the separate edge upload, neighbor lookups and
`index_add_` into fresh accumulators. The importer still checks for multiple
device transfers and mutations through aliases. The [boundary tests](../libreloc/python/tests/torch_frontend/test_graphsage_lookup.py)
exercise changing IDs and batch lengths, invalid indices and compiler rejection.

Other dimensions, CUDA indices, empty tensors, non-dense sources, `out=`,
autograd, nonblocking copies and additional layouts/value transforms remain
PyTorch operations. Escaping gathered intermediates and unsafe mutations also
prevent fusion. A standalone CPU `index_select` is unchanged. Invalid indices
fall back before launch so the original PyTorch bounds error is preserved.
This is separate work from the completed view support in #210.

`test_indexed_plan.py` checks compiler-to-runtime execution in a fresh process
without Torch, malformed wire data and invalid bindings. Compiler lit tests
cover verification, folding, unsupported chains and v0/v1 compatibility.
`test_index_select.py` checks portable artifact admission, native host execution, bounds/capacity validation,
rounding, dynamic CUDA capture and stale index snapshots. The runnable
`libreloc/python/examples/torch_index_select.py` compares completed eager and
fused feature transfers with the GNN example's 128-column shape. Any measured
gain applies to that region; it is not an end-to-end GNN speedup.

`torch.gather`, `Tensor.gather` and `aten.gather.default` support blocking
H2D from a CPU FP32 or FP16 matrix with an optional FP32↔FP16 cast. Both
the source and the CPU int32/int64 index matrix must be nonempty, dense
row-major and zero-offset. Either axis works, including negative spellings.

```python
def load_samples(features, columns):
    return torch.gather(features, -1, columns).half().cuda()
```

The result has exactly the index shape. On the other axis the index extent
may be smaller than the source extent. No broadcasting occurs. The compiler
folds `reloc.gather` and the optional cast into one indexed plan. Each call
snapshots the current indices and checks bounds before dispatch. Invalid
indices return to PyTorch for its bounds error. Empty inputs, `sparse_grad=True`,
`out=`, mutation inside the region and unsupported layouts stay in PyTorch.
Run `python -m bench.issue333.gather_rows --profile` for transfer and request
timings, including a separate native index preparation measurement.

Explicit-axis `torch.take_along_dim`, `Tensor.take_along_dim` and
`aten.take_along_dim.default` use the same source, layout and cast rules
with an **int64** CPU index matrix. For example, a `[1, 64]` index matrix
can select 64 columns from each row of a `[128, 256]` source.

```python
def load_shared_columns(features, columns):
    return torch.take_along_dim(features, columns, dim=-1).half().cuda()
```

On the non-selected axis, the extents must agree or one operand must have
extent 1. The compiler verifies the broadcast shape. The execution plan
keeps the indices compact even when many results share the same ID.
With an explicit axis PyTorch 2.14 wraps signed IDs modulo the selected
source extent. Omitting the dimension or passing `dim=None` stays in PyTorch
to preserve flattening and its distinct bounds errors. Empty tensors,
unproven broadcasts and `out=` also retain the original graph. Run
`python -m bench.issue333.take_along --profile` to compare allocation
events, index payloads and completed transfers.

Read-only `torch.nn.functional.embedding`, `torch.embedding` and
`aten.embedding.default` can start an indexed region. Use a dense CPU FP32
or FP16 table and a positive-rank CPU int32 or int64 ID tensor. Both operands
must be nonempty, row-major and zero-offset. A blocking H2D copy can include
one FP32↔FP16 cast.

```python
def load_tokens(weight, tokens):
    return torch.nn.functional.embedding(tokens, weight, padding_idx=0).half().cuda()
```

For `[16,128]` IDs and a `[4096,128]` table, the verified result is
`[16,128,128]`. Each call reads the current rows, including the stored value
of a valid padding row. Repeated IDs preserve their order. An invalid ID
returns to the original lookup before transfer. Scalar or empty IDs, unproven
padding bounds, gradient-requiring calls, `max_norm`, `scale_grad_by_freq`,
sparse gradients and pooling stay in PyTorch. Use
`python -m bench.issue333.embedding_rows --profile` for the CPU-table
comparison and a separate GPU-resident control.

The indexed executor uses the retained typed transform/H2D ring. Chunks
contain whole rows for `index_select` and `embedding` or individual elements
for `gather` and `take_along_dim`. All write directly to staging. Configure
`pinning="pinned"` in `RelocBackend(transfer_options=...)` to permit asynchronous
DMA; unconfigured automatic pinning remains pageable. Source descriptors and
symbolic metadata proofs are reused. Each call snapshots and validates current
indices and builds a fresh native request; index values and input tensors are
not retained in a request cache.

Advanced indexing (`features[nodes]`) has different negative-index semantics
and is not captured. For the PR #162 GNN workload, move the nonnegative row
selection inside the compiled function using the explicit `index_select` form
above. Graph sampling and model inference remain outside this measured region.
Additional layouts after selection currently fall back; the supported result
layout is dense with the source's inner dimensions preserved.

EmbeddingBag sum-pooling is not indexed-selection support. Pooling remains in
Torch, with its original FP32 accumulation and ordering; narrowing individual
embeddings before the reduction can change results. The separate DLRM coverage
and opportunity measurement is documented with the [#222 qualification](qualification/index-select/README.md).
That report also compares completed full producer regions against eager Torch,
Inductor, and the pre-fusion Sym path, including small-selection regressions.

Compile and persist a verified artifact explicitly, then bind its symbols from
the concrete source tensor before calling the standalone runtime:

```python
import pyreloc
from reloc_torch import CompilerClient, CompiledRecipe

compiled = CompilerClient("/path/to/sym-reloc-export").compile(recipe)
compiled.save("recipe.reloc.json")
compiled = CompiledRecipe.load("recipe.reloc.json")
plan = pyreloc.load_plan(compiled.plan_bytes)
bound = pyreloc.bind(plan, compiled.bind_values(source_tensor))
```

This surface prepares and binds a host relocation plan only; the sections
below describe execution.

## Scheduling blocking indexed H2D transfers

Omit `indexed_h2d` to keep the native heuristic. To compare schedules on
the same compiled lookup, configure a separate backend for each run.

```python
import torch
from reloc_torch import IndexedH2DPolicy, RelocBackend

def lookup(features, ids):
    return features.index_select(0, ids).half().cuda()

backend = RelocBackend(
    compute_backend="inductor",
    indexed_h2d=IndexedH2DPolicy(mode="fixed", chunk_size=8 << 20, buffers=2),
)
try:
    with torch.inference_mode():
        run = torch.compile(lookup, backend=backend, dynamic=True, fullgraph=True)
        result = run(torch.randn(311, 100), torch.arange(122_177) % 311)
        print(backend.stats()["indexed_h2d"])
finally:
    backend.close()
```

`fixed` takes a positive target in wire bytes, after any cast. Here each
FP16 row occupies 200 bytes, so an 8 MiB target fits 41,943 complete rows.
The last of three chunks carries the remaining 38,291 rows. Omit `buffers`
to inherit the backend setting. An explicit count must be positive and
agree with any explicit `transfer_options["n_buffers"]`.

`IndexedH2DPolicy(mode="whole")` stages the entire result for a single
upload. `IndexedH2DPolicy(mode="auto", calibration=None)` lets the
[native selector](typed-h2d-pipeline.md#automatic-indexed-uploads) choose
for each request. Supply a `pyreloc.Calibration` to override schedule rates.
Set the buffer cap in `transfer_options`. Neither mode takes a fixed target
or buffer count. All policies respect resource limits
and apply only to blocking indexed transfers in ordinary and prepared FX
execution. They leave admission, per-call index validation and other transfers
unchanged. A custom runtime owns its own settings.

The counters `executions` and `chunks` accumulate across native indexed
uploads. Until the first one completes, `last` is `None`. It then records
the requested `mode` (`legacy`, `fixed`, `whole` or `auto`), `chunk_size` and
`buffers` alongside the observed `host_pipeline`, `host_chunks`,
`host_chunk_bytes` (largest chunk) and `host_buffers`. In auto mode,
`last["decision"]` includes the selected schedule, evidence, decision time,
actual copies and staging bytes. A small fixed-mode
request can fit in one chunk. The [schedule tests](../libreloc/python/tests/torch_frontend/test_indexed_h2d_policy.py)
check both execution paths and show how to distinguish a fallback.
See the [compiled GraphSAGE measurements](../bench/issue428/README.md)
for the cost of selection and comparisons against intact Inductor.

## Direct H2D for a padded image pair

`RelocBackend(stack_h2d="direct")` opts into placing two dense FP32 CPU
images directly into one fresh CUDA batch. The default is
`stack_h2d="staged"`. Use static, nonempty, contiguous CHW inputs at
storage offset zero, with matching channel counts. Both pinned and pageable
inputs work. Stack on the leading axis after optionally padding only the
right and bottom edges with positive zero on the same CUDA device.

| `stack_h2d` option | Initialization | H2D calls |
|---|---|---|
| `direct` (C1) | Full output | One per channel |
| `direct_padding` (C2) | Padding only | One per channel |
| `direct_geometry` (C3) | Full output | One per image |
| `direct_geometry_padding` (C2 + C3) | Padding only | One per image |

```python
import torch
from torch.nn.functional import pad
from reloc_torch import RelocBackend

def batch(a, b):
    return torch.stack([pad(a.to("cuda:0"), (0, 3, 0, 0)),
                        pad(b.to("cuda:0"), (0, 0, 0, 2))])

backend = RelocBackend(compute_backend="inductor", stack_h2d="direct_geometry_padding")
try:
    with torch.inference_mode():
        run = torch.compile(batch, backend=backend, fullgraph=True, dynamic=False)
        result = run(torch.randn(3, 5, 4), torch.randn(3, 3, 7))
        assert result.shape == (2, 3, 5, 7)
finally:
    backend.close()
```

The compiler checks both stack slots against the original pad maps.
An unsupported stack recipe keeps the FX region. Live input guards run
before submission. The native path validates allocation spans, row and
plane strides and device pitch limits before the first write. Initialization
and copies use the caller stream. The call blocks until completion and retains all
buffers. Errors after submission propagate without retry. CUDA graph
capture is unsupported.

Padding-only initialization clears the right strip of the valid rows and
the entire bottom strip. Only the bottom strip includes the corner. An
image that fills its slot needs no initialization. Shape-specific copies
use a contiguous transfer for a full slot, a 2D transfer when channels
can be combined into rows or adjacent planes, and a 3D transfer when
both row and plane strides are needed. These paths use no Sym staging
or intermediate CUDA tensor.

`backend.stats()` reports `direct_stack_payload_bytes` and
`direct_stack_zero_bytes` over successful calls. The first counts valid
pixels in bytes. The second counts initialized bytes. `direct_stack_last`
reports the most recent copy modes in operand order, number of copy
calls, ordered fill modes and initialized bytes. See the
[DETR comparison](../bench/issue430/GEOMETRY.md) for measured trade-offs.

### Inspect or force a padded stack plan

For a graph with a single eligible two-image stack, use
`RelocBackend(compute_backend="inductor")` to inspect all nine plans before
editing FX. The first seven IDs match the [DETR controls](../bench/issue430/SEARCH.md).
The first row delegates the whole region to Inductor through the Sym backend.

| `stack_plan` ID | FX retained inside the region | H2D payload | Explicit device temporaries |
|---|---|---|---|
| `detr.v1/keep_fx` | Original uploads, pads and stack | Compact | Two compact images |
| `detr.v1/separate_transfers` | Stack | Padded | Two padded images |
| `detr.v1/stack_transfer` | None | Padded | None |
| `detr.v1/direct_stack` | None | Compact, C1 | None |
| `detr.v1/direct_padding` | None | Compact, C2 | None |
| `detr.v1/direct_geometry` | None | Compact, C3 | None |
| `detr.v1/direct_geometry_padding` | None | Compact, C2 + C3 | None |
| `detr.v1/compact_inductor` | Original pads and stack | Compact, B1 | One flat buffer for both images |
| `detr.v1/compact_triton` | None | Compact, B2 | One flat buffer for both images |

Using `batch` from the example above, the following code inspects the choices
and explicitly keeps both pads and the join visible to Inductor.

```python
inputs = (torch.randn(3, 5, 4), torch.randn(3, 3, 7))
backend = RelocBackend(compute_backend="inductor", stack_plan="detr.v1/keep_fx")
try:
    with torch.inference_mode():
        for plan in backend.stack_plans(torch.fx.symbolic_trace(batch), inputs):
            print(plan.plan_id, plan.wire_bytes, plan.staging_bytes, plan.rejection)
        run = torch.compile(batch, backend=backend, fullgraph=True, dynamic=False)
        result = run(*inputs)
        assert backend.stats()["live_handles"] == 0
finally:
    backend.close()
```

Inspection can populate the compiler cache. It registers no handles and
submits no transfers. Execution alone binds just the requested plan.
`keep_fx` needs no Sym compilation. Omitting `stack_plan` preserves the
existing default and the `stack_h2d` controls. Use the default `stack_h2d`
setting and disable consumer layout rewriting when forcing a plan.
The separate transfer plan also requires placement policies and prepared
execution to be off so that neither can redirect an individual upload.

`wire_bytes`, `staging_bytes` and `cacheable_bytes` follow stack operand
order. Each staged transfer needs a ring of the reported minimum capacity.
The native cache rounds each slot even for a ring too large to retain.
The two blocking uploads can reuse a ring or evict one between calls.
Both must individually fit the live limit before either can start.
`device_scratch_bytes` counts explicit intermediates separately from the
fresh `output_bytes`. Actual peak usage also depends on Inductor fusion,
workspace, allocator reuse and previously retained buffers.

All plans use the caller's current CUDA stream. Sym uploads block until
complete. Inductor controls completion of any remaining FX work. A static
rejection is reported in `plan.rejection`. An invalid forced choice raises
without substituting another plan. Runtime device and allocation failures
can still occur. No transfer is retried after submission.

### Compact uploads with Inductor layout

Use `RelocBackend(compute_backend="inductor", stack_plan="detr.v1/compact_inductor")`
to control the blocking uploads while preserving layout fusion opportunities.
The native placement checks both dense FP32 inputs and the fresh CUDA backing
before copying either image. Two contiguous copies use the current stream in
stack operand order. A single stream synchronization completes both uploads.
The backing stays live through its two CHW views and their Inductor consumer.
The original padding values, pad positions and stack remain in FX.

With the optional Torch extension and an indexed CUDA destination, the
graph handle owns three bound tensor specifications. Each call passes the
two live tensors and a fresh backing to one native check and submission.
All three storage offsets must be zero. The adapter reads the current Torch
stream on every call. Builds without the bridge and unindexed destinations
continue to use the Python descriptor path. Execution errors propagate
without replay.

The `stack_scratch_bytes` option caps this plan's compact device allocation
at 32 MiB by default. The required capacity is the sum of the two unpadded
image sizes. A smaller cap gives `stack_scratch_limit` before registration.
This cap excludes the final output, driver allocations and Inductor workspace.
The plan requests no host staging and retains no scratch between calls.
Both pageable and pinned inputs use the same blocking contract. Existing
nonblocking pinned transfers have a separate admission and lifetime contract.

`backend.stats()` reports `compact_stack_payload_bytes` and
`compact_stack_copy_calls` for completed uploads. The
[B1 comparison](../bench/issue448/README.md) checks generated wrappers,
actual CUDA activity and completed latency against intact Inductor.

### Compact uploads with Triton layout

Force `stack_plan="detr.v1/compact_triton"` with Inductor for an indexed
CUDA destination. B2 shares B1's scratch limit, upload counters, two
blocking copies and single stream wait. It requires Triton and the same
dense CHW, right/bottom positive-zero padding proof as direct placement.
The layout uses signed 32-bit element indices and one grid row per
batch/channel plane. A batch with at least 2³¹ elements or more than
65,535 planes is rejected before registration.

The handle prepares the kernel for the selected device before dispatch.
One launch on the current stream copies pixel bits and writes every pad
element in the fresh output. Same-stream allocation keeps the compact
backing safe through its last read. The layout is asynchronous with
respect to the host. Neither upload nor layout errors trigger a retry.
See the [blocking comparison](../bench/issue448/FUSED.md).

## Integer and boolean layout transfers

```python
def upload(ids):
    return ids.t().contiguous().cuda()


def download(mask):
    return mask.t().contiguous().cpu()
```

For blocking H2D and D2H, `RelocBackend` can fold a materialized permutation
with supported reshapes on dense, zero-offset, positive-rank `int32`, `int64`,
`uint8` and `bool` tensors. Inputs and results keep their logical dtype.
Each boolean occupies one byte. A GPU embedding table can consume the
uploaded IDs in Inductor. This support does not extend the element types
accepted for indexed reads, padding, casts or quantization.

Unaligned integer storage returns to PyTorch with `unaligned_storage`.
Noncontiguous roots, unmaterialized noncanonical results and nonblocking
copies retain the existing layout and transfer exclusions. Direct copies
and reshape-only transfers stay with PyTorch (`native_dense_copy`). Explicit
identity plans remain available through `reloc_torch.backend.identity_recipe`
and `CompilerClient.compile`. The distinction avoids paying staging overhead
when there is no layout work to combine with the transfer.

Run `python -m bench.issue333.storage_payloads --profile` for direct copy
controls, isolated reorders in both directions and token lookup requests
with the embedding table resident on CUDA.

## Host scalar masked fill

```python
def scores(x, mask):
    return x.masked_fill(mask, -float("inf")).cuda()
```

Capture with `dynamic=False`. The source and mask must be dense, zero-offset
CPU inputs of positive static shape. Use FP16 or FP32 for the source and
`torch.bool` for the mask. A mask of shape `[3, 1]` on `[2, 3, 5]` reads with
strides `[0, 1, 0]`. Each invocation snapshots three predicate bytes and fills
the selected rows directly in host staging. Only the result crosses to CUDA.
The mask can change between calls. The fill scalar is constant and converted
to the source type during import. Signed zero, infinities and NaNs are supported.

This fold covers the out-of-place scalar form followed by a blocking H2D
without conversion. Source expansion, tensor values, escaping intermediates,
mutation, in-place fills and CUDA predicates stay with PyTorch. CUDA-only
consumers can still fuse in Inductor. Backend statistics report physical
predicate bytes in `masked_fill_mask_bytes` separately from `typed_payload_bytes`.
The default uses one worker for row broadcasts up to 1 MiB to avoid multiple
small uploads. Explicit thread and pool settings take precedence.

## R2: tensor, stream and lifetime adapter ([#146](https://github.com/JueonPark/sym/issues/146))

`reloc_torch.transport.prepare_transfer(compiled, source, device, *,
non_blocking=False)` validates without allocating or launching: frontend
metadata guards, exact symbol binding, the standalone binder, the destination
descriptor, the direction implied by the recipe against the real source/target
devices, storage identity read from `tensor.untyped_storage()` (allocation
base, capacity, offset), CUDA ownership through `cudaPointerGetAttributes`
(`device_mismatch`), and the native span/plan-fit proof
(`pyreloc.validate_transfer_source`). Expected exclusions raise
`UnsupportedRecipe` with the reasons above plus `direction_mismatch`,
`cuda_unavailable`, `nonblocking_unavailable`, `insufficient_capacity`,
`unsupported_layout`, `integer_overflow` and `plan_mismatch`.
`execute_transfer(request)` rechecks the source (stale requests are errors,
not fallbacks), allocates the fresh dense destination on the target device,
orders libreloc's private streams after the caller's current CUDA stream on
the transfer device, runs the blocking forward transfer, and returns the
destination once that request completed. Requests are single-use.

Forward D2H applies the requested recipe to a CUDA source (staging copy plus
forward host gather); it never routes through the inverse-scatter `d2h`. The
`(2, 3, 4) -> permute(1, 2, 0)` witness and the transpose/pad recipes compare
against independently constructed CPU results, not round trips.

## T3: guarded custom op, graph replacement and eager routing ([#136](https://github.com/JueonPark/sym/issues/136))

For compiled surrounding compute, opt into
`RelocBackend(compute_backend="inductor")` under `torch.no_grad()` or
`torch.inference_mode()`. The default still runs surrounding FX compute eagerly.
See [composition coverage and limitations](torch-integration.md#compose-transfers-with-inductor-225)
and [model-inclusive performance qualification](../bench/issue225/README.md).

For measured native/CPU/GPU transform selection, opt into
`RelocBackend(placement=PlacementPolicy(profile, context=...))`.
See [completed-call placement](completed-placement.md) for qualified recipes,
profile compatibility, calibration, and conservative fallback behavior.

`reloc_torch.RelocBackend(compiler=..., runtime=...)` is a callable
`torch.compile` backend and `reloc_torch.eager_transfers(backend=...)` is a
scoped dispatch mode. Both route through one executor,
`reloc_torch.runtime.execute_or_fallback`, which runs every expected guard
(metadata, exact symbol binding, symbol reconciliation, extent family,
declared output metadata, adapter preflight) before a destination is allocated
or work is launched, and runs the saved original region exactly once on an
expected rejection. Errors after the launch decision surface as
`ExecutionError` with recipe/direction context and are never retried.

```python
import torch
from reloc_torch import RelocBackend, eager_transfers

backend = RelocBackend()  # SYM_RELOC_EXPORT / SYM_OPT select the R1 exporter
compiled = torch.compile(fn, backend=backend, dynamic=True)
with torch.no_grad():
    y = compiled(x)                 # accepted regions call reloc_torch::transfer
    with eager_transfers(backend=backend):
        w = weight.to("cuda")       # eligible eager transfers use the same adapter
print(backend.stats())              # dynamo_compiles, plan_compiles, symbol_binds,
                                    # cache_hits, runtime_executions, fallbacks, ...
backend.close()
```

Implemented and tested on the qualified baseline (observed 2026-09-22):

- `reloc_torch::transfer(Tensor src, str handle, SymInt[] symbols, SymInt[] out_shape,
  SymInt[] out_strides, Device device) -> Tensor`, registered once through
  `torch.library.custom_op` with `mutates_args=()`. The fake kernel is
  `torch.empty_strided(out_shape, out_strides, dtype=src.dtype, device=device)`
  and consults no registry, binder, compiler or runtime. Real results are
  verified to be fresh, zero-offset tensors with exactly the declared metadata.
  `torch.library.opcheck` with inference tensors ran the 2.14.0 default set
  `test_schema`, `test_autograd_registration`, `test_faketensor`,
  `test_aot_dispatch_dynamic`: all `SUCCESS` on a CPU source (CPU build) and on
  a CUDA source (cu126 build, result produced by the recorded fallback). Direct
  gradient-requiring calls fail at call time; entry points fall back before the op.
  A module reload or duplicate import reuses the live registration: re-registering
  would replace the dispatcher entry and invalidate `OpOverload` objects already
  captured as FX node targets.
- Every result handed back by either entry point, from the adapter or from the
  original region once the promised metadata is known, passes
  `reloc_torch.runtime.verify_result`: fresh storage, declared shape, dtype,
  zero offset and device, and declared strides on every extent larger than one.
- Graph replacement preserves the captured `GraphModule`, inserts `sym_size`
  symbols and symbolic output shape/stride nodes, erases only verified member
  nodes, and keeps every rejected region's original nodes. Live graphs own their
  handle registrations; artifact-cache eviction cannot invalidate them; a
  guard miss replays only the region, never the enclosing graph's effects.
- Eager interception admits only what T1's `classify` admits (real blocking
  CPU/CUDA `aten._to_copy` of plain dense tensors with unchanged dtype); it
  compiles one symbolic identity artifact per rank/dtype/direction and reuses
  the common cache. Nested scopes, exceptions, other threads and a compiled
  function inside a scope never offload twice.
- Artifacts are cached in a bounded LRU (default 128) keyed by canonical recipe,
  frontend/compiler identity, wire version, dtype/layout family, transfer
  semantics and runtime capability identity; rejections share that identity and
  bound; concurrent same-key requests compile once.
- `requires_grad` excludes a source only while grad mode is enabled, when
  execution would be gradient-requiring; under `torch.no_grad()` parameters and
  buffers are ordinary dense inputs for both the eager and the graph path
  (Dynamo guards the captured grad mode; the graph callable re-checks per call).
- Dynamo does not trace a frame while the eager dispatch mode is active: a
  `torch.compile` call first executed inside `eager_transfers` runs eagerly and
  its transfers are offloaded there, once each. Compile outside the scope for
  graph replacement; a compiled function run inside the scope executes its
  custom op with interception suspended and never offloads twice.
- Importer refinement: `Tensor.contiguous()` after a non-dense layout is accepted
  when the ShapeEnv proves every extent is at least two (Dynamo's 0/1
  specialization), which is exactly when the materialization is unconditional.
  Those extents are recorded as candidate guards and enforced at bind time
  (`singleton_extent` fallback), so the original region and the recipe agree on
  output metadata over the accepted family. Derived extents such as `s0 // 64`
  remain `conditional_materialization`.

CUDA evidence for T3 comes from the second environment below: an NVIDIA GeForce
RTX 2080 Ti (capability 7.5, four devices, driver 595.71.05), CUDA toolkit
12.6.3 (`nvcc` V12.6.85) at `/tmp/sym-cuda-toolkit-12.6.3`, PyTorch
2.14.0+cu126 listing sm_50–sm_90, and a cp314 extension built with
`RELOC_ENABLE_CUDA=ON`. Real Dynamo captures of `x.to("cuda").transpose(0, 1).contiguous()`
are rewritten (one artifact reused across shapes) and produce PyTorch-exact
values, strides, offsets and devices through the recorded fallback; excluded
regions (`copy_`, mutation through a view, returned/shared intermediates, two
transfers, noncontiguous results, view-only functions) show zero replacement and
identical values, aliases and version counters.

| Gate (T3 [#136](https://github.com/JueonPark/sym/issues/136), R2 [#146](https://github.com/JueonPark/sym/issues/146), T4 [#137](https://github.com/JueonPark/sym/issues/137)) | Status on 2026-09-23 |
| --- | --- |
| Registration, fake metadata, opcheck (CPU and CUDA sources) | Passed |
| Graph safety, fallback before launch, handle lifetime, close | Passed |
| Eager routing, reentrancy, threads, nonblocking exclusion | Passed |
| Missing runtime/compiler capability, invalid bindings, empty/rank-0, dtype/layout: reason and zero launches on CUDA tensors | Passed |
| Real H2D and forward D2H through compiled graphs (identity, transpose, reshape+transpose, pad; f32/f16/i8; pinned/pageable) | Passed with R2 (`runtime_executions >= 1`, exact values/strides/offsets) |
| Direct adapter H2D/D2H (identity, transpose, pad, permutation witness; f32/f16/i8; sizes 64/128/192; no_copy identity still copies) | Passed |
| Side-stream D2H after a delayed producer, nondefault-stream H2D consumed there and on the default stream | Passed (three repetitions, 40 dependent matmuls of delay) |
| Repeated allocate/transfer/free/reuse, exception cleanup, idempotent close, stale/consumed requests | Passed (64 iterations, prepared requests collected, < 1 MiB retained) |
| Transfer to a non-current CUDA device (multi-GPU host) and four concurrent threads | Passed on a four-device host |
| Native validation before any copy (one byte short, overflow, pad-only regions), host-to-host forward path, single use, backend failure | Passed (`libreloc-test` `Transfer.*`, both builds) |
| Symbolic reuse: one artifact for sizes 128/192/256 (1 plan compile, 3 binds, 3 executions), symbolic capture verified, divisibility miss surfaces PyTorch's error with zero launches, strided input falls back, float16 is a distinct family | Passed (CUDA) plus a CPU host-adapter variant |
| Prepared weights: live-slot resolution, in-place/`.data`/NumPy/`load_state_dict`/replacement/tie invalidation, fresh outputs, close/invalidate/GC cleanup, grad-mode replay | Passed (CPU host adapter; the issue's GPU live-slot test on CUDA) |
| Prefold bridge conformance (declared int8 semantics through `s8_gather_quant`), validation, lifecycle | Passed; quantized weight preparation itself stays gated on C4 (`typed_artifacts_unavailable`): C3's typed artifact and binding exist ([reloc-export.md](reloc-export.md), `pyreloc.bind_typed`) and R3 executes typed plans and publishes the prefold capability (`pyreloc.typed_prefold_spec`, [runtime-dispatch.md](runtime-dispatch.md)); T4 wires them behind C4's conformance gate |

Only the "R2 absent" regression test now skips, by design. Still excluded:
nonblocking transfers outside the [pinned FX subset](#compiled-nonblocking-uploads-335),
mutation (`copy_`), gradients, subclasses, nonzero offsets, non-dense sources,
casts, and regions T2 does not import (for example a Dynamo `contiguous()`
after a derived extent such as `s0 // 2`, which is `conditional_materialization`
under dynamic shapes and needs static shapes).

Exact counts for this revision. CPU environment: CPython 3.14.7
(`cpython-314-x86_64-linux-gnu`, GIL enabled), PyTorch 2.14.0+cpu, NumPy 2.5.3,
pytest 9.1.1, pybind11 3.0.4, extension
`build/torch-cpu/python/pyreloc/_pyreloc.cpython-314-x86_64-linux-gnu.so`.
CUDA environment: the same interpreter and dependency versions with PyTorch
2.14.0+cu126 (CUDA 12.6) and the `build/torch-cuda` extension.

| Command | Environment | Result |
| --- | --- | --- |
| `pytest libreloc/python/tests -m 'not gpu' -q` | CPU | 493 passed, 1 skipped (R2 present), 123 deselected |
| `ctest --test-dir build/torch-cpu -R 'libreloc-test\|reloc-runtime'` | CPU | 3 of 3 passed (`Transfer.*` included) |
| `pytest libreloc/python/tests/torch_frontend -q` (all marks) | CUDA | 401 passed, 3 skipped (1 R2-absent regression, 2 float32-only witness variants) |
| `pytest libreloc/python/tests/torch_frontend/test_transport.py -m gpu -q` | CUDA | R2 acceptance, all passed (part of the row above) |
| `ctest --test-dir build/torch-cuda -R 'libreloc-test\|reloc-runtime'` | CUDA | 3 of 3 passed (`CudaPipeline` and `Transfer.*` included) |

The pre-R2 counts (244/454 CPU, 272 passed + 44 R2 skips CUDA) and the pre-T4
counts (471 CPU, 373 CUDA) are recorded in the git history of this file.

## T4: dynamic inputs and weight lifecycle ([#137](https://github.com/JueonPark/sym/issues/137))

The installation, activation and boundary guide is
[Torch integration](torch-integration.md). T4 adds:

- **Symbolic reuse evidence.** `torch_dynamic_transfers.py` compiles
  `x.reshape(x.shape[0] // 64, 64).t().contiguous()` followed by a transfer
  once and runs sizes 128/192/256: one plan compile, three symbol binds, three
  runtime executions, one Dynamo callback, exact results, in both directions
  (D2H compiles the forward computation from a CUDA root). Running the test
  first exposed two importer gaps, now fixed: `Tensor.t()` joins the
  normalization vocabulary, and a derived extent such as `s0 // 64` is proven
  at least two from Dynamo's own inequality guards (`Ne(s0 // 64, 1)`,
  `Ne(s0 // 64, 0)` plus non-negativity), so the `contiguous()` region is
  accepted with that extent as a bind-time guard. Declaring a minimum with
  `mark_dynamic` is not an alternative: Dynamo rejects the reshape guard.
- **Prepared inference weights.** `prepare_weights(module, recipes, *,
  backend, stable=False)` resolves fully qualified parameter/buffer slots on
  the live module at every `get`, returns fresh tensors, never rewrites slots
  or `requires_grad`, replays through PyTorch when autograd is live, and with
  `stable=True` keeps the transformed host layout only while identity,
  descriptor, storage, mutation version and a byte snapshot all match.
  Counters `weight_preparations` and `weight_invalidations` are separate from
  plan compilation. `torch_weight_loading.py` on CUDA: observation classifies
  9 events (3 `module_to` candidates, 6 `load_state_dict` mutations); eager
  `module.to("cuda")` under `no_grad` executes 3 relocations with no fallback;
  stable preparation reports 4 preparations and 2 invalidations across
  repeated gets, an in-place update and a `load_state_dict`.
- **Prefold bridge, gated.** `pyreloc.prefold_s8` (Torch-free, owned,
  validated) reproduces the declared int8 semantics byte for byte through the
  fused gather path; `reloc_torch.prefold` reports
  `typed_artifacts_unavailable` until C4 qualifies the typed recipes C3
  defines and R3 executes (`reloc_torch.recipe.Quantize` compiled with
  `--typed`, dispatched by `reloc_torch.dispatch`; the S8 prefold capability
  is `pyreloc.typed_prefold_spec`), so float weights are never quantized. Handoff fact: a compiled identity artifact
  coalesces to one axis, so `s8_quant_pack` needs a channel-preserving plan.

Observed on 2026-09-09: regular-GIL CPython 3.14.7,
`cpython-314-x86_64-linux-gnu`, PyTorch 2.14.0+cpu and 2.14.0+cu126
(CUDA 12.6), NumPy 2.5.3, pytest 9.1.1, pybind11 3.0.4. Each environment
uses its separately built cp314 extension. Exact resolved versions, extension
paths, records, exclusions and named scenario outcomes are in the compact
[CPU evidence](torch-evidence/cpu.json) and [CUDA evidence](torch-evidence/cuda.json).

The CUDA host is an NVIDIA GeForce RTX 4070 Ti SUPER, capability 8.9,
driver 595.79, NVCC 12.6.85. Its cu126 wheel lists sm_50, sm_60, sm_70,
sm_75, sm_80, sm_86, sm_90; allocation, kernel and CPU round-trip succeeded
on actual Ada hardware. A literal sm_89 cubin is not required for compatible
kernel execution. Turing qualification remains pending hardware.

| Python scenario | Raw Dynamo target | ATen observation | Direction / semantics | Candidate and current exclusion |
| --- | --- | --- | --- | --- |
| `.to("cuda")`, `.cuda()` | `to`, `cuda` | `aten._to_copy.default` | H2D | **Supported** (opt-in): blocking dense inference float32/float16/int8, zero offset, plain tensors, via `RelocBackend` regions or `eager_transfers`; validated on RTX 2080 Ti with R2 |
| `.cpu()` | `cpu` | `aten._to_copy.default` | D2H | **Supported** (opt-in) with the same restrictions; forward relocation of the CUDA source |
| `copy_` | `copy_` | `aten.copy_.default` | H2D/D2H mutation | No; `mutation` |
| Frozen module parameters and buffers `.to()` | Not captured by this raw recipe | `aten._to_copy.default` | H2D, phase `module_to` | **Supported** (opt-in) inside `eager_transfers` under the same restrictions; weight lifecycle management is T4 |
| `load_state_dict` | Not captured by this raw recipe | `aten.copy_.default` | H2D mutation into resident weights/buffers | No; `mutation` |
| Same-device `.to()` | `to` (when retained) | No eager dispatch for no-op | Identity/alias; no transfer | No; proven identity is `same_device_noop` |
| `.to(copy=True)` | Not captured by this raw recipe | `aten._to_copy.default` | Same-device allocation | No; `same_device_copy` |
| `.to(float16)` | `to` | `aten._to_copy.default` | Same-device cast | Same device alone: no, `same_device_transfer` (nothing to relocate; eager `.to(dtype)` stays `typed_transform_unavailable`). Riding a transfer (`.to("cuda", float16)`, or a cast next to the transferring region): **yes** since C4, as a typed recipe (`Cast ieee_rne` / `exact`) compiled with `--typed` and dispatched by R3 ([typed-relocation-support.md](typed-relocation-support.md)) |
| `reshape`, `transpose` | `reshape`, `transpose` | `aten.view.default`, `aten.transpose.int` | Metadata-only views in tested recipe | No; `layout_only` |
| `contiguous` | `contiguous` | `aten.clone.default` | Materializes tested transposed view | No as an eager transfer; `unsupported_operator`. Inside a captured region T3 accepts it when Dynamo proves every extent >= 2 (guarded `singleton_extent`), otherwise `conditional_materialization` |
| Constant pad | `torch._C._nn.pad` | `aten.constant_pad_nd.default` | Padding recipe | No; compiler/runtime evidence absent |
| Symbolic size and division | `operator.floordiv` with shape input | `aten.sym_size.int`, `operator.floordiv` | Shape expressions | No; not a transfer |
| Intervening `add_` | `add_` | `aten.add_.Tensor` | Mutation; provenance cleared | No; `mutation` |
| Nonblocking `.to()` | `to` | `aten._to_copy.default` | H2D | [Pinned direct FX uploads](#compiled-nonblocking-uploads-335). Eager and D2H keep PyTorch. |

Current tests: [raw Dynamo / symbolic ATen / real CUDA graph tests](../libreloc/python/tests/torch_frontend/test_graph_inventory.py),
[eager CPU/CUDA observations](../libreloc/python/tests/torch_frontend/test_inventory.py),
[pure eligibility contract](../libreloc/python/tests/torch_frontend/test_contract.py),
and [CLI accounting/failure tests](../libreloc/python/tests/torch_frontend/test_inventory_cli.py).
R2 tests: [transport adapter](../libreloc/python/tests/torch_frontend/test_transport.py)
and native [`TransferTest.cpp`](../libreloc/test/TransferTest.cpp).
T3 tests: [preflight and fallback](../libreloc/python/tests/torch_frontend/test_runtime.py),
[registration and fake metadata](../libreloc/python/tests/torch_frontend/test_custom_op.py),
[graph rewriting and eager safety](../libreloc/python/tests/torch_frontend/test_backend.py),
[keys, eviction, ownership and counters](../libreloc/python/tests/torch_frontend/test_cache.py),
and [actual transfers, streams and allocations](../libreloc/python/tests/torch_frontend/test_transfers_gpu.py).

Metadata snapshots contain shapes, strides, offset, dtype, device index, pinning,
layout, subclass status and capacity. Symbolic expressions are strings, never
forced to integers. Actual FX FakeTensor is accepted as metadata, without retaining
Torch objects in records. Absent tensor metadata is `metadata_unavailable`.
Graph inventory is read-only, never executes a graph, and uses the same pure
`classify` function as eager observations. Raw targets remain unchanged; a
boundary description is not authorization to rewrite them.

Eager `requires_grad` is captured at dispatch time below autograd, not from a
post-autograd output. A source requiring gradients excludes training. Nonzero
offsets, empty tensors, unsupported rank/dtype/device/layout, user subclasses,
nonblocking requests and mutation retain explicit exclusion reasons. Nearby layout
history is conservative and clears on mutation or unrelated arithmetic.

Reproduce from the repository root after installing
[requirements](../libreloc/python/requirements-torch-test.txt), selecting the CPU
index or cu126 index explicitly. Use current uv (qualified with 0.12.11) to install
Python 3.14.7; older catalogs may not contain this release. Configure each fresh
build with its exact `Python_EXECUTABLE`, `PYBIND11_FINDPYTHON=ON` and environment's
`pybind11_DIR`; CUDA additionally selects the CUDA 12.6 toolkit and
`RELOC_ENABLE_CUDA=ON`.

```bash
export TORCH_PYTHON=/tmp/sym-torch-cpu/bin/python
export TORCH_BUILD="$PWD/build/torch-cpu"
export PYTHONPATH="$TORCH_BUILD/python"
export SYM_OPT="$TORCH_BUILD/sym/tools/sym-opt"
export SYM_RELOC_EXPORT="$TORCH_BUILD/sym/tools/sym-reloc-export"
"$TORCH_PYTHON" -m pytest libreloc/python/tests/torch_frontend -m 'not gpu' -q
"$TORCH_PYTHON" libreloc/python/examples/torch_transfer_inventory.py --device cpu --output /tmp/inventory-cpu.json
export TORCH_PYTHON=/tmp/sym-torch-cuda/bin/python
export TORCH_BUILD="$PWD/build/torch-cuda"
export PYTHONPATH="$TORCH_BUILD/python"
export SYM_OPT="$TORCH_BUILD/sym/tools/sym-opt"
export SYM_RELOC_EXPORT="$TORCH_BUILD/sym/tools/sym-reloc-export"
"$TORCH_PYTHON" -m pytest libreloc/python/tests/torch_frontend -m gpu -q
"$TORCH_PYTHON" -m pytest libreloc/python/tests/torch_frontend/test_custom_op.py libreloc/python/tests/torch_frontend/test_transfers_gpu.py libreloc/python/tests/torch_frontend/test_backend.py -m gpu -q
PATH=/tmp/sym-cuda-toolkit-12.6.3/bin:$PATH "$TORCH_PYTHON" libreloc/python/examples/torch_transfer_inventory.py --device cuda --output /tmp/inventory-cuda.json
```

The CUDA build used for T3 was configured with `-DRELOC_ENABLE_CUDA=ON
-DCUDAToolkit_ROOT=/tmp/sym-cuda-toolkit-12.6.3
-DCMAKE_CUDA_COMPILER=/tmp/sym-cuda-toolkit-12.6.3/bin/nvcc
-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++` (the toolkit runfile installs without
root through `--toolkitpath`/`--defaultroot`). The `configure_file` copies of
`reloc_torch` in `$TORCH_BUILD/python` precede the source tree on `PYTHONPATH`;
rebuild `pyreloc_ext` after editing the package so tests see current sources.

The CLI exits nonzero on scenario failure or unavailable requested CUDA. CPU
runs explicitly mark `.cuda()` as not requested. Every scenario reports event
and cross-device transfer counts, including no-ops. Optional observation also
works from a CMake build configured with pybind11 disabled; importing
`reloc_torch` remains Torch-free until an observation entry point is called.
The legacy runtime CI job keeps Torch absent, while the sibling CPU job installs
3.14.7 and builds its own ABI-specific artifacts.

## Per-row INT8 weight restore (#337)

`RelocBackend` recognizes an adjacent inference region with two dense,
zero-offset CPU inputs, an INT8 matrix and a matching FP32 row vector.
For example, the following weight restore is eligible.

```python
def restore(q, scales):
    a = q.to("cuda:0", non_blocking=True)
    b = scales.to("cuda:0", non_blocking=True)
    return (a.float() * b[:, None]).half()
```

Both uploads must have the same CUDA device and blocking mode. A host
product followed by a blocking upload also qualifies. The column may use
`unsqueeze(1)` or `unsqueeze(-1)`. The compiler binds the live scales by
row in `reloc.dequantize` with zero point zero. It preserves the FP32
multiply followed by one `reloc.cast` to FP16 with ties-to-even rounding.
Another use of an intermediate prevents the fold.

A device product selects the qualified CUDA stages at wire boundary zero.
For a nonblocking pair, both inputs must be pinned. The runtime submits a
single typed group with the code matrix and a snapshot of the row vector.
An event orders the caller stream after conversion. Unlike a direct upload,
binding requires the CPU to read the scales. When the caller stream still
has work, the runtime preserves the original pair before reading any scale.
Order other producers and keep inputs unchanged as for direct uploads.

With the optional Torch extension, a backend caches up to four retired
native groups for nonblocking pairs. Each entry specializes the plan,
concrete symbols, source and destination layouts, CUDA device and **exact
FP32 scale bytes**. The runtime snapshots the scales once per eligible call
after checking producer readiness. Changing the scales binds a new revision
unless those exact bytes are already cached. Invalid scales never publish
an entry. Even in-place edits through NumPy are visible. The INT8 codes
are read from the current source on every call. A hit checks live storage,
allocates a fresh result and rebinds both tensor pointers.

The least recently used group is evicted first. Each cached scale key is
at most 64 KiB, so idle keys consume at most 256 KiB. Native parameter
copies in the bound group and its slot, and the one outstanding transfer,
are additional. Larger scale vectors and builds without the extension use
single-use typed requests. These still qualify for the same fused kernel.
`row_scale_bindings`, `row_scale_rebinds`, `row_scale_evictions` and
`row_scale_one_shots` distinguish these paths. The blocking and host
product implementations are unchanged.

Each backend permits one outstanding fused group with a 64 MiB scratch
budget and up to 32 MiB of retained buffers. Admission reserves the larger
of the code size and the retention limit, plus two copies of the scale
vector. This leaves space for the scales even when the allocator reuses
an oversized code buffer. A busy slot, unsupported scale, failed binding
or excessive scratch requirement runs the original region. Launch failures
propagate. The next submission and `backend.stats()` poll the event.
`backend.close()` drains it.
For asynchronous groups, `row_scale_kernel_launches`, `row_scale_copy_calls`,
`row_scale_scratch_peak_bytes` and the typed dispatch report describe
completed work. Synchronize the caller stream before collecting totals.
Native scratch includes device buffers and pinned staging outside the
PyTorch CUDA allocator.

## Compiled nonblocking uploads (#335)

`RelocBackend` can replace `host.to("cuda:0", non_blocking=True)` or
`host.cuda(non_blocking=True)` in an inference graph. The host input must
be a pinned, dense, zero-offset placeholder with canonical strides and a
positive static shape. The supported dtypes are FP16, BF16, FP32 and int8.
A [wire-v6 plan](reloc-plan-format.md#wire-format-v6) preserves the dtype
and shape. Device consumers, including Qwen's transpose, contiguous copy
and unbind, stay in the graph.

The caller must finish CPU writes before submitting the upload. Order
pending CUDA producers on the destination's current stream, using
`wait_stream` or `wait_event` for another stream. Keep the host contents
and allocation unchanged through completion, including through aliases.
The caller can drop the Python tensor immediately. The native event keeps
its storage alive through DMA. Consume the result on the same stream or
use normal PyTorch cross-stream dependencies and allocator tracking.

The backend polls completed events at each submission. It retains at most
16 outstanding input storages across its graphs and drains them on
`close()`. At capacity it runs the original transfer once. Pageable inputs,
host transforms, casts within the upload, nonblocking downloads, unsupported
layouts and rejected plans also keep PyTorch semantics. A submission error
propagates without retry. If completion cannot be proved the runtime
quarantines the source storage.

## Explicit asynchronous groups and model prefetch (#223)

`TransferQueue` submits prepared layout/typed groups and returns a
`TransferCompletion`. CPU binding, transformation and CUDA enqueueing happen on
the submitting thread. GPU completion is asynchronous. This explicit API
has its own queue and handle lifetime. Indexed recipes are excluded.

```python
from reloc_torch import TransferQueue, prepare_transfer_group

with TransferQueue("cuda:0", max_in_flight=2,
                   max_output_bytes=128 << 20,
                   max_scratch_bytes=64 << 20) as queue:
    # Requests come from prepare_transfer() / prepare_typed_transfer().
    with queue.submit(prepare_transfer_group(requests)) as completion:
        outputs = completion.wait_stream()  # current CUDA consumer stream
        consume_on_gpu(*outputs)
        completion.release()  # capture the end of this consumer's use
```

- `wait_stream(stream=None)` adds a CUDA event dependency and records allocator
  use on each consumer stream. It returns H2D outputs without a host wait. Enqueue
  every use on those streams before `release()`; do not enqueue further uses
  after release. Multiple consumers may register before release.
- `wait()` completes the producer and any D2H CPU transformation and returns a
  `GroupResult`, including the final report. GPU outputs also register the current
  consumer stream; use `wait_stream(other_stream)` for other consumers. `done()` polls that same completion;
  a successful poll may run the final CPU transformation. D2H/mixed groups reject
  `wait_stream()`; use `wait()` before reading their host outputs.
- CPU sources must already be ready and must remain immutable until `wait()` or
  `done()` proves completion. A consumer event wait alone does not permit CPU
  mutation. Submission binds current scale/parameter values; no values are cached
  across groups. The group retains sources, parameter snapshots and outputs.
- CUDA sources default to an event dependency on the caller's current producer
  stream. `submit(..., producer_stream=stream)` overrides it. CPU-only H2D groups
  are independent of caller compute. Their outputs are allocated on a dedicated
  allocation stream, which the native copy queue orders after.
- Submission serializes within a queue and drains the previous **producer**
  before reusing scratch. Its already-enqueued model consumer can keep running.
  Default limits are two retained output groups, 128 MiB of outputs, and 64 MiB
  combined host/device scratch. Admission exceeding either output limit raises
  `BufferError` without consuming the new group; close an earlier completion.
  Inputs/checkpoints, model activations and tensors kept by callers after close
  are outside these limits. Pinning applies to runtime staging, not to a direct
  caller-owned source; pin the source explicitly when appropriate.
- `close()` / `cancel()` drain submitted producer work and registered consumers;
  cancellation cannot retract CUDA operations. A released slot remains reserved
  until close. Queue/window context managers drain on early exit and model
  exceptions. Unknown producer completion quarantines native owners/scratch;
  unknown consumer completion retains its tensor owners and disables the queue.
  Completion/resource destruction drains producers, but use context managers
  for deterministic consumer cleanup. Inherited queues reject use after fork.

`queue.prefetch(groups)` is a context-managed iterator. After the caller enqueues
one consumer, advancing the iterator submits the next group while that consumer
runs. At capacity it retires the oldest consumer's captured event, rather than
waiting for all subsequent work on the same stream. A group is prepared only
when its iterable yields it; no unrequested experts are loaded.

The workload helpers expose this through `WeightFetcher.prefetch`:

```python
with common.WeightFetcher(report, implementation="cuda_dequant_relocate") as weights:
    logits, cache = gpt.forward(tokens, start, cache,
                                lambda q, s: weights.fetch(q, s, tokens.device),
                                prefetch=weights.prefetch)
    output = moe.forward(inputs, weights.fetch, routes.append,
                         prefetch=weights.prefetch)
```

The GPT loop groups four matrices per layer. MoE first resolves the current
block's routing and token selections, then groups two matrices per active expert.
MoE prefetch currently requires one GPU; it does not speculate across routing
barriers or implement multi-GPU scheduling. Prefetch requires retained resources.
Existing CLI runs remain blocking; the optional Python callback and
[`model_prefetch.py`](../bench/issue223/model_prefetch.py) exercise the new path.
The benchmark includes matched Torch and Inductor transfer-conversion prefetch,
identical model compute, startup/drain diagnostics and cases with little or no
lookahead. Measurements and trace evidence are in
[`bench/issue223/README.md`](../bench/issue223/README.md).

## Cold-start preparation

Use [`PreparedTransfers` and the opt-in compiler artifact cache](transfer-preparation.md)
to compile expected recipes and explicitly warm representative shapes before
serving. Live inputs remain validated on every call; resource capacities are
bounded and setup/retirement are reported separately from serving latency.
