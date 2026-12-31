# Compact DETR uploads with Inductor layout

[PR 2 of #448](https://github.com/JueonPark/sym/issues/451) tests whether
two contiguous blocking H2D copies can retain Inductor's layout fusion.
**Retain intact Inductor for all six tested conditions.** B1 kept fusion
and removed one stream wait. Paired assembly medians still took 5.99–12.64%
longer. The [plan selector](../../docs/torch-support.md#compact-uploads-with-inductor-layout)
stays opt-in. This study uses the three original COCO pairs from
[#430](../issue430/GEOMETRY.md). These are development cases. Fresh
confirmation belongs to [#454](https://github.com/JueonPark/sym/issues/454).

## What runs

- A and repeat A independently compile the original function with Inductor.
- Keep selects `detr.v1/keep_fx` through Sym. Its FX graph must match A.
- B1 selects `detr.v1/compact_inductor`. Sym uploads the two inputs to one
  flat allocation on the current CUDA stream, waits once and returns the
  backing. The original pads and stack consume disjoint CHW views.
- Eager runs alongside the four compiled paths in each randomized block.

### Pair 0

A's wrapper makes two compact CUDA allocations and two blocking copies.
B1's wrapper calls one Sym op returning 3,371,157 floats. The second view
starts at element 2,047,488. Both wrappers allocate the final batch and
launch one fused Triton kernel. Neither materializes the two padded images.

| Storage or activity | A | B1 |
|---|---:|---:|
| H2D bytes | 8,189,952 + 5,294,676 | 8,189,952 + 5,294,676 |
| Compact device bytes | 13,484,628 | 13,484,628 |
| Final output bytes | 42,645,336 | 42,645,336 |
| Blocking stream waits | 2 | 1 |
| H2D calls | 2 | 2 |
| Layout kernels | 1 | 1 |

B1 requests zero Sym host staging and retains no compact device allocation
across calls. The 32 MiB scratch cap applies to the sum of the two image
sizes. The backing stays live until the fused layout reads it. The allocation
peaks below come from Torch and exclude external driver memory.

## Completed latency

The [measured revision](https://github.com/JueonPark/sym/tree/5e51f4ee94e3999fede93d1fe431a42d3cfa9f0b)
ran on one RTX 4070 Ti SUPER and Ryzen 7 7800X3D under WSL2, with
Torch 2.14.0+cu126, Triton 3.8.0 and eight CPU threads. Each of seven fresh
processes ran one setup call, three warm-ups and 20 randomized paired
blocks per case on a nondefault stream. Device synchronization brackets
each timed call. Pinning and preprocessing happen before timing. The
detector uses the same eager model and resident mask in every arm.

Tables show milliseconds. Compute p50 and nearest-rank p95 within a
process, then take the median across processes. Positive gain means B1
finished sooner. Gain is the median of paired process values
`100 × (A − B1) / A`. The 95% interval uses 10,000 paired bootstrap
resamples of the seven processes. Intervals are per case. The replay
also returns setup times, A/A variation and both alternative comparisons.

### Batch assembly

| Pair | CPU input | A p50 | Repeat A p50 | Keep p50 | B1 p50 | A p95 | B1 p95 | B1 gain | 95% CI (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | pageable | 1.031 | 1.020 | 1.048 | 1.133 | 1.473 | 1.606 | -5.99% | [-11.30, -4.81] |
| 0 | pinned | 0.756 | 0.760 | 0.777 | 0.824 | 0.870 | 0.923 | -8.94% | [-9.93, -8.10] |
| 1 | pageable | 1.073 | 1.107 | 1.112 | 1.208 | 1.486 | 1.362 | -12.64% | [-13.63, -7.65] |
| 1 | pinned | 0.817 | 0.821 | 0.826 | 0.880 | 0.920 | 0.992 | -7.61% | [-7.79, -6.89] |
| 2 | pageable | 1.131 | 1.164 | 1.184 | 1.280 | 1.550 | 1.632 | -9.98% | [-11.03, -5.67] |
| 2 | pinned | 0.826 | 0.825 | 0.857 | 0.894 | 0.909 | 1.002 | -7.25% | [-8.81, -4.53] |

B1 lost to A, repeat A and Keep on all six paired medians. Against A,
41 of 42 process comparisons were slower. The median paired cost was
61–136 µs. The first call including compilation took 31.9–34.9 ms for A
and 134.0–143.6 ms for B1 across the six process medians. These first
calls can reuse disk caches.

The median allocation peaks for A and B1 were identical on all three
pairs at 56,130,560, 57,666,048 and 57,842,176 bytes. For pair 0,
three processes showed 649,216 fewer bytes for B1 with each input
type. The measured peak includes allocator rounding.

### Full detection

| Pair | CPU input | A p50 | Repeat A p50 | Keep p50 | B1 p50 | A p95 | B1 p95 | B1 gain | 95% CI (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | pageable | 88.550 | 88.128 | 88.184 | 88.346 | 89.163 | 88.841 | -0.16% | [-0.33, +0.23] |
| 0 | pinned | 87.759 | 87.853 | 87.573 | 87.944 | 88.407 | 88.966 | -0.11% | [-0.28, +0.27] |
| 1 | pageable | 88.559 | 88.499 | 88.760 | 88.694 | 92.020 | 92.034 | -0.15% | [-0.42, +0.11] |
| 1 | pinned | 89.172 | 88.182 | 88.361 | 88.711 | 90.850 | 90.324 | -0.18% | [-0.37, +0.17] |
| 2 | pageable | 88.982 | 88.633 | 88.852 | 88.900 | 89.846 | 90.018 | -0.09% | [-0.39, +0.09] |
| 2 | pinned | 88.323 | 88.577 | 88.189 | 88.481 | 90.050 | 90.058 | -0.13% | [-0.18, +0.18] |

All six paired intervals include zero. The small change in full detection
time gives no evidence of a detector win. The median peak for both
paths was 1,221,332,480 bytes on every case. Pairing matters here.
For example, pair 0 pageable has a lower B1 p50 across processes, yet
B1 was slower in five of the seven matched processes. Dividing the two
aggregated medians would reverse the sign of the reported effect.

## Where the time goes

Nsight Systems 2025.6.3 captured three warmed assemblies per arm and case
in a separate process. All 12 generated wrappers and 72 compiled ranges
passed the checks. The two CUDA copies use the original host memory type
and the same stream as the fused layout. The harness adds two device
synchronizations around each range, excluded from the stream wait counts.

Each cell shows A / B1 in µs, taking separate medians over the three traces.
The first column of timings runs from the NVTX range start to the first
`cudaMemcpyAsync` call and includes harness overhead. Active counts GPU copy
time. Span also includes the gap between copies. The next gap runs from the
end of the second GPU copy to the start of the layout kernel.

| Pair | CPU input | To first API | Active | Copy gap | Span | To kernel | Layout |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | pageable | 183.3 / 296.2 | 986.3 / 1005.1 | 131.2 / 103.4 | 1114.6 / 1108.6 | 86.7 / 110.7 | 40.3 / 41.8 |
| 0 | pinned | 162.6 / 249.7 | 498.6 / 499.0 | 78.8 / 1.4 | 577.4 / 500.5 | 63.8 / 87.7 | 41.1 / 43.6 |
| 1 | pageable | 225.2 / 364.2 | 747.5 / 757.1 | 99.9 / 50.0 | 835.8 / 805.2 | 53.1 / 78.6 | 40.7 / 42.8 |
| 1 | pinned | 162.1 / 249.0 | 555.7 / 556.4 | 66.1 / 1.7 | 622.1 / 558.0 | 65.6 / 89.6 | 75.8 / 79.1 |
| 2 | pageable | 152.5 / 241.5 | 662.9 / 666.3 | 77.5 / 64.0 | 738.3 / 738.5 | 40.7 / 64.2 | 89.6 / 100.6 |
| 2 | pinned | 152.8 / 264.9 | 562.3 / 562.6 | 52.4 / 1.2 | 614.7 / 563.7 | 48.3 / 70.4 | 104.3 / 111.3 |

For pinned inputs, B1 reduced the gap between copies from 52–79 µs to
1–2 µs. Active H2D time changed by less than 1 µs. The first copy API
started 87–112 µs later and the kernel started another 22–24 µs later
relative to the end of the final copy. With pageable inputs, the gap
between copies remained 50–103 µs. Reducing the number of waits alone
did not recover the additional time around the copies.

Both generated kernels use two masked loads and one output store for
pair 0. B1 reads the second image at an offset in the first pointer's
allocation. Its layout kernel took 41.8 µs in the pageable trace and
43.6 µs in the pinned trace. A separate GPU kernel in [B2](https://github.com/JueonPark/sym/issues/452)
will need to account for the time spent entering and leaving the upload
op as well. The traces isolate intervals. They do not attribute the entire
difference to Python or CUDA, and their timings include profiler overhead.

## Reproduce

Use a CUDA build with the project's Torch environment, cached DETR checkpoint
and COCO val2017 assets as in the [baseline](../issue430/README.md). Set
`COCO` to the directory containing `val2017` and `annotations`. Use a fresh
output directory. Replay checks common provenance and distinct processes.

```sh
out=build/compact-study
python -m bench.issue448.compact collect "$out" --assets "$COCO"
python -m bench.issue448.compact replay "$out" > "$out/timing.json"
python -m bench.issue448.activity wrappers "$COCO" --output "$out/wrappers"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/activity" python -m bench.issue448.activity collect "$COCO"
python -m bench.issue448.activity report "$out/activity.sqlite" > "$out/trace.json"
```
