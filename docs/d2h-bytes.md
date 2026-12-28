# Automatic blocking downloads to bytes

A CUDA FP16 tensor can cross the device boundary at six different points in
this inference function. Both this function and the equivalent expression
with `.cpu()` after `.to(torch.uint8)` use the same placement rule.

```python
import torch
from reloc_torch import D2HPolicy, RelocBackend

def to_host_bytes(x):
    return (x.cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)

backend = RelocBackend(compute_backend="inductor", d2h_policy=D2HPolicy())
try:
    run = torch.compile(to_host_bytes, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x = torch.rand(2, 17, device="cuda", dtype=torch.float16)
        assert torch.equal(run(x), to_host_bytes(x))
        print(backend.stats()["d2h_bytes"])
finally:
    backend.close()
```

The example uses the compatibility heuristic. See
[shadow observation](completed-cost-evaluator.md#observe-the-heuristic-in-torch)
and [opt-in graph admission](completed-cost-evaluator.md#apply-a-static-d2h-decision)
for comparing the original graph to verified implementations.

## Eligibility and semantics

The region starts at a plain CUDA FP16 graph input with positive static
extents, rank 1–64, canonical row-major strides and zero offset. The FX
importer accepts one blocking CPU transfer at either end, exact FP32
widening, unit clamp, a constant integer-valued multiplier in [1, 255],
ties-to-even rounding and conversion to unsigned bytes in that order.
It rejects escaping intermediates, mutation, a floating result, unsupported
layouts, nonblocking calls and gradient-requiring execution.

The compiler folds one verified chain into `reloc.d2h_plan`. The native
[wire v5](reloc-plan-format.md#wire-format-v5) decoder checks the shape,
scale, original cut and legal cuts. The frontend checks the recipe, stage
order and hashes against the manifest before replacement. A rejected
artifact or empty choice set preserves the FX region.
Live guard failure runs the saved region. Transfers complete on the caller's
current CUDA stream. Each result owns fresh pageable CPU storage, including
when pinned staging is enabled.

Widening every finite half to FP32 is exact. For clamped inputs, multiplication
needs at most 11 + 8 significant bits, within FP32 precision. The fused
implementation maps NaN to zero, clamps infinities to the endpoints and uses
round-to-nearest-even before the byte store. CUDA tests compare all 65,536
half encodings against PyTorch for both original placements and for a
non-RGB shape with scale 127.

## Placement

A cut counts the operations completed on the GPU. For N elements, each
candidate has pageable and pinned staging variants.

| Cut | Last GPU stage | Transfer | Device scratch |
|---|---|---|---|
| 0 | None | FP16, 2N | 0 |
| 1 | Widen | FP32, 4N | 4N |
| 2 | Clamp | FP32, 4N | 4N |
| 3 | Scale | FP32, 4N | 4N |
| 4 | Round | FP32, 4N | 4N |
| 5 | Convert to bytes with Torch | UINT8, N | 5N |
| 5 | Fused Triton pack | UINT8, N | N |

`D2HPolicy` defaults to 256 MiB of device scratch and zero pinned bytes.
An explicit backend pinning requirement gets 256 MiB of pinned allowance
when no D2H policy is supplied. Limits apply to live tensor payloads per
invocation, excluding the source, allocator rounding, runtime internals and
other concurrent calls. Pinned staging costs the full transfer size. A
pinned cut 5 additionally copies to pageable output. With zero device
scratch and ordinary pageable transfers the only legal cut is 0.

The selector minimizes estimated compute, transfer and allocation time
after filtering by budgets, transfer options and kernel availability.
Nominal bandwidths are 400 GB/s for GPU passes, 40 for CPU passes, 14 for
pageable transfers and 24 for pinned transfers. The model charges 4 µs
per GPU launch, 3 µs per CPU pass, 2 µs per allocation and a 5 µs pinned
premium. These are heuristics. `force_cut` restricts the search for
measurement and `allow_triton=False` disables the fused candidate.

The [D2H decision benchmark](../bench/issue401/README.md) compares this
heuristic with both intact Inductor graphs and eligible forced paths. It
includes direct measurements with Triton disabled and restricted scratch,
plus a pinned staging control that returns pageable storage.

`stats()["d2h_bytes"]` gives the last plan, selected row, all cost terms
and rejection reasons. Executions and observed bytes accumulate across
completed plans on that backend. Observed bytes use the actual wire
tensor size. Separate Nsight traces below check the physical transfers.
`folded_executions` counts completed verified plans. `triton_executions`
and `torch_executions` identify the selected implementation. The compiler
generates the plan and selects from existing implementations, including
the handwritten packer shared with #306. This path has zero native
libreloc executions and uses no prepared H2D resources.

### Inspecting the alternatives

Given a v5 plan from the exporter, a CPU-only build can describe a CUDA
target without importing Torch or running a kernel.

```python
import pyreloc

plan = pyreloc.load_d2h_plan(plan_bytes)
rows = plan.describe(triton=False, max_device_bytes=4 * plan.elements)
assert len(rows) == 14
assert [row["cut"] for row in rows if row["reason"] is None] == list(range(5))
```

`reloc::costmodel::describeD2H` enumerates the table above in order,
pageable then pinned for each entry. Each native candidate shares an
immutable snapshot of the plan. Its ID identifies the implementation
revision, cut and staging mode, for example `triton_pack.v1@5/pinned`.
The revision tracks the implementation contract. The installed Torch and
Triton versions belong to the target.

Each physical pass depends on the preceding pass. Compute passes name a
half-open range of stages, so the fused pack covers [0, 5) in one launch.
Buffers record their first and last use. An in-place pass reuses its input
buffer. The final buffer is always fresh pageable storage. The Python
snapshots summarize launches, traffic and allocations for the existing
heuristic. They include the first exclusion for each rejected row, even
when several rows transfer the same number of bytes.

The caller supplies Triton availability and can disable pinned staging
with `pinned_available=False`. Triton requires fewer than 2³¹ elements.
The Torch cut 5 scratch footprint must fit a signed 64-bit byte count.
`force_cut` can only narrow the eligible set. The frontend still reports
the heuristic estimates for excluded rows for compatibility and ranks
only eligible rows.

For offline comparison with the unchanged FX graph, the
[completed-cost evaluator](completed-cost-evaluator.md) accepts measured
intervals for the same row IDs. Its decisions leave this backend's
dispatch unchanged.

## Real-ESRGAN x4plus

For each size, both automatic graphs selected cut 5 with the handwritten
Triton packer and pageable output. Each graph compiled once and completed
31 conversions with zero fallbacks and no graph breaks. All measured arms
returned identical bytes, shapes, strides and their expected pinning.
Nsight measured one D2H per conversion across 48 independent checks.
Moving the CPU-first transfer halved the bytes at every size.

At 4K, automatic conversion took 2.794 ms at p50. The original eager
graph took 65.677 ms, Inductor on the original graph took 7.074 ms and
Inductor GPU packing took 2.501 ms. The last comparison favors Inductor.
The automatic choice beat all six forced Torch cuts for conversion at
each size. Full requests include model execution and have much closer
medians among GPU packers. At 4K, automatic placement took 1003.26 ms
against 1002.25 ms for Inductor GPU packing. The pinned controls have
a different output contract and lower conversion latency.

### How to read the measurements

- RTX 4070 Ti SUPER, Torch 2.14.0+cu126, eight CPU threads, FP16 RRDBNet,
  deterministic cuDNN, inference mode and a nondefault stream. Conversion
  starts from a resident dense CHW output. A request starts from a resized
  CPU FP32 image and includes H2D, the same eager model, contiguous CHW
  materialization, conversion and D2H. Loading, decoding and resizing are
  outside the timed region. Timings include synchronization.
- `host` and `gpu` are the two eager orders. `inductor_host` compiles
  the original CPU-first expression. `inductor_gpu` compiles GPU packing
  and then calls ordinary `.cpu()`. `auto` and `auto_device` use Sym +
  Inductor on the CPU-first and GPU-first expressions. `cut0` to `cut5`
  force each boundary with Torch stages. All compiled functions use
  `fullgraph=True` and `dynamic=False`.
- Only the four `_pin` arms return fresh pinned outputs. They use the same
  blocking copy contract with eager GPU, Inductor GPU, direct Triton and
  explicit #306 packing, respectively. All other arms return pageable bytes.
- Cold is the first conversion including lazy setup. Later arms can reuse
  code in the same process. Model first use is recorded separately.
  Warm samples rotate arm order, with 20 conversions and eight requests
  per arm after a separate initial call. p95 uses nearest rank and is the
  maximum of eight requests. Peaks measure incremental Torch CUDA
  allocations above the resident baseline, excluding CPU and pinned pools.

### 1280 × 720

First model call 414.67 ms. Latencies in ms, D2H in bytes and warm peaks in MiB.

| Arm | Cold | Conversion p50 / p95 | Request p50 / p95 | D2H | Peak conversion / request |
|---|---:|---:|---:|---:|---:|
| `host` | 9.36 | 2.577 / 3.907 | 71.11 / 106.95 | 5529600 | 0.00 / 486.49 |
| `inductor_host` | 8892.05 | 0.789 / 0.961 | 63.15 / 65.28 | 5529600 | 0.00 / 486.49 |
| `gpu` | 20.73 | 0.456 / 0.560 | 62.51 / 66.38 | 2764800 | 21.27 / 486.49 |
| `inductor_gpu` | 661.62 | 0.432 / 0.516 | 65.60 / 101.29 | 2764800 | 2.64 / 486.49 |
| `gpu_pin` | 3.52 | 0.343 / 0.452 | 85.82 / 122.53 | 2764800 | 21.27 / 486.49 |
| `inductor_pin` | 0.42 | 0.322 / 0.355 | 63.68 / 83.43 | 2764800 | 2.64 / 486.49 |
| `triton_pin` | 26.96 | 0.279 / 0.321 | 66.45 / 96.59 | 2764800 | 2.64 / 486.49 |
| `explicit_pin` | 3.20 | 0.309 / 0.379 | 64.54 / 90.98 | 2764800 | 2.64 / 486.49 |
| `auto` | 85.73 | 0.549 / 0.608 | 63.01 / 96.10 | 2764800 | 2.64 / 486.49 |
| `auto_device` | 59.26 | 0.531 / 0.613 | 64.93 / 122.12 | 2764800 | 2.64 / 486.49 |
| `cut0` | 59.56 | 1.377 / 2.346 | 64.96 / 109.24 | 5529600 | 0.00 / 486.49 |
| `cut1` | 55.49 | 1.811 / 3.712 | 63.71 / 86.85 | 11059200 | 10.73 / 486.49 |
| `cut2` | 61.82 | 1.730 / 1.837 | 66.85 / 96.35 | 11059200 | 10.73 / 486.49 |
| `cut3` | 65.78 | 1.721 / 2.529 | 63.55 / 83.16 | 11059200 | 10.73 / 486.49 |
| `cut4` | 68.07 | 1.499 / 1.757 | 66.02 / 83.59 | 11059200 | 10.73 / 486.49 |
| `cut5` | 59.31 | 0.587 / 0.660 | 63.43 / 83.60 | 2764800 | 13.36 / 486.49 |

### 2560 × 1440

First model call 382.20 ms. Latencies in ms, D2H in bytes and warm peaks in MiB.

| Arm | Cold | Conversion p50 / p95 | Request p50 / p95 | D2H | Peak conversion / request |
|---|---:|---:|---:|---:|---:|
| `host` | 33.22 | 27.830 / 37.921 | 408.27 / 412.71 | 22118400 | 0.00 / 1942.01 |
| `inductor_host` | 473.85 | 3.092 / 9.879 | 386.27 / 387.97 | 22118400 | 0.00 / 1942.01 |
| `gpu` | 1.72 | 2.476 / 3.024 | 383.61 / 388.67 | 11059200 | 84.38 / 1942.01 |
| `inductor_gpu` | 294.37 | 1.258 / 2.180 | 383.19 / 384.11 | 11059200 | 10.55 / 1942.01 |
| `gpu_pin` | 9.49 | 1.884 / 2.204 | 382.79 / 384.62 | 11059200 | 84.38 / 1942.01 |
| `inductor_pin` | 0.85 | 0.766 / 0.990 | 382.38 / 384.00 | 11059200 | 10.55 / 1942.01 |
| `triton_pin` | 0.65 | 0.679 / 1.005 | 381.28 / 383.15 | 11059200 | 10.55 / 1942.01 |
| `explicit_pin` | 0.64 | 0.737 / 0.949 | 381.67 / 384.42 | 11059200 | 10.55 / 1942.01 |
| `auto` | 60.72 | 1.257 / 1.544 | 382.26 / 384.62 | 11059200 | 10.55 / 1942.01 |
| `auto_device` | 66.20 | 1.249 / 1.631 | 383.46 / 387.43 | 11059200 | 10.55 / 1942.01 |
| `cut0` | 70.37 | 10.303 / 11.748 | 391.91 / 400.42 | 22118400 | 0.00 / 1942.01 |
| `cut1` | 96.41 | 25.165 / 28.392 | 407.24 / 409.59 | 44236800 | 42.19 / 1942.01 |
| `cut2` | 81.22 | 24.357 / 26.509 | 405.10 / 407.41 | 44236800 | 42.19 / 1942.01 |
| `cut3` | 79.29 | 23.796 / 27.614 | 406.11 / 410.17 | 44236800 | 42.19 / 1942.01 |
| `cut4` | 78.80 | 22.925 / 27.946 | 404.85 / 407.51 | 44236800 | 42.19 / 1942.01 |
| `cut5` | 59.44 | 2.397 / 6.202 | 382.47 / 383.62 | 11059200 | 52.73 / 1942.01 |

### 3840 × 2160

First model call 1004.99 ms. Latencies in ms, D2H in bytes and warm peaks in MiB.

| Arm | Cold | Conversion p50 / p95 | Request p50 / p95 | D2H | Peak conversion / request |
|---|---:|---:|---:|---:|---:|
| `host` | 80.99 | 65.677 / 90.638 | 1079.98 / 1082.67 | 49766400 | 0.00 / 4370.66 |
| `inductor_host` | 511.49 | 7.074 / 26.028 | 1026.59 / 1029.87 | 49766400 | 0.00 / 4370.66 |
| `gpu` | 10.93 | 5.775 / 7.408 | 1003.39 / 1006.15 | 24883200 | 189.84 / 4370.66 |
| `inductor_gpu` | 304.70 | 2.501 / 3.276 | 1002.25 / 1004.09 | 24883200 | 23.73 / 4370.66 |
| `gpu_pin` | 24.67 | 4.506 / 9.244 | 1003.09 / 1003.87 | 24883200 | 189.84 / 4370.66 |
| `inductor_pin` | 1.45 | 1.547 / 2.526 | 1001.77 / 1019.16 | 24883200 | 23.73 / 4370.66 |
| `triton_pin` | 1.34 | 1.440 / 1.956 | 1001.83 / 1018.13 | 24883200 | 23.73 / 4370.66 |
| `explicit_pin` | 1.40 | 1.521 / 1.947 | 1002.03 / 1018.28 | 24883200 | 23.73 / 4370.66 |
| `auto` | 78.21 | 2.794 / 3.879 | 1003.26 / 1018.53 | 24883200 | 23.73 / 4370.66 |
| `auto_device` | 63.13 | 2.779 / 11.336 | 1002.18 / 1013.52 | 24883200 | 23.73 / 4370.66 |
| `cut0` | 108.09 | 27.359 / 47.191 | 1049.69 / 1055.05 | 49766400 | 0.00 / 4370.66 |
| `cut1` | 113.40 | 59.924 / 62.568 | 1062.59 / 1064.60 | 99532800 | 94.92 / 4370.66 |
| `cut2` | 119.77 | 57.904 / 63.109 | 1058.66 / 1061.51 | 99532800 | 94.92 / 4370.66 |
| `cut3` | 120.88 | 56.371 / 61.087 | 1057.50 / 1059.70 | 99532800 | 94.92 / 4370.66 |
| `cut4` | 105.58 | 52.927 / 58.375 | 1054.22 / 1068.43 | 99532800 | 94.92 / 4370.66 |
| `cut5` | 67.05 | 6.705 / 14.766 | 1004.41 / 1018.57 | 24883200 | 118.65 / 4370.66 |

## Reproduction

Use the [Real-ESRGAN assets](../bench/real_workloads/README.md) and a CUDA
build with the Torch frontend, Triton, `SYM_OPT` and `SYM_RELOC_EXPORT`
configured. Run from the repository root.

```sh
python -m bench.issue333.d2h_bytes --assets "$assets" --output results.json
for h in 720 1440 2160; do
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "trace-$h" python -m bench.issue333.d2h_bytes --assets "$assets" \
    --trace-height "$h" --output "profile-$h.json"
done
```

Each trace captures one warmed conversion per arm. Join copies to their
enclosing NVTX ranges in each SQLite export.

```sql
SELECT n.text, m.copyKind, m.bytes, m.streamId, m.end - m.start AS duration_ns
FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN NVTX_EVENTS n
ON n.start <= m.start AND n.end >= m.end
WHERE n.text IS NOT NULL ORDER BY m.start
```

[Raw samples, hashes, plans and memory](qualification/d2h-bytes/results.json) ·
[Per-arm CUPTI copy records](qualification/d2h-bytes/copies.json)
