# Bound compact placement

[Issue #459](https://github.com/JueonPark/sym/issues/459) measures the
submission path for [B1](../issue448/README.md). Both versions upload the
two original FP32 tensors into one fresh allocation on the caller stream,
block once, then let Inductor run the original padding and stack.

## Results

**Keep B1 opt-in.** The prepared bridge lowered assembly return p50 by
1.13–9.09% across six paired medians, winning 40 of 42 process comparisons.
Completed assembly p50 improved by 1.87–6.68% (36/42). All 21 pinned
comparisons improved, while the intervals for pageable pairs 0 and 2
include zero. Completion p95 regressed by 0.45% and 2.71% on those two
pageable cases. Intact Inductor still won five of six assembly medians.

**Full detection has no consistent completion improvement.** Its p50
changed by −0.57% to +0.14% and all six intervals include zero. Host return
varied more, including a 1.87% regression on pageable pair 0. The median
of all intact Inductor request samples within each process drifted from
87 ms to over 120 ms across the study. We retained all processes and
compare arms within the same randomized runs.

### How to read the measurements

[B1](placement.py) selects the Python descriptor path at graph registration.
Prepared selects the native Torch bridge. Both use the same build, op schema,
per-call graph guards, 32 MiB limit, copy executor and diagnostics. This
comparison isolates the bridge in the new build. Keep delegates the original
FX graph through Sym. Inductor compiles it directly.

The first four tables show **B1 / prepared** in each latency column.
Negative latency changes are improvements.
Positive changes are regressions. Compute the median and nearest-rank p95
of 20 randomized blocks after one first call and three warmups per process. Report the median across seven fresh
processes and the median of their paired changes
`100 × (prepared − reference) / reference`. Percentages use unrounded pairs.
Paired changes can differ in sign from the difference between two independent
medians. For example, pinned pair 0's completion p95 fell in five of seven
pairs even though the median of the prepared p95 values was higher.
The 95% intervals resample the seven process pairs 10,000 times per case.
The six development cases share the three [COCO pairs](../issue401/detr.py)
and have no held-out confirmation.

- [Raw paired blocks](samples.csv) include both elapsed times in
  µs, execution order and signed changes. Eager participated in the order
  as a correctness control.
- [Process pairs](pairs.csv) include all p50 and p95 values, first calls,
  binding and peak allocations.
- [All three comparisons](comparison.csv) include signed changes, intervals
  and faster-process counts for both endpoints, both percentiles and setup.

Return measures the host interval through the callable's return. It includes
the blocking H2Ds. Completion adds the final device synchronization.
Assembly returns the batch. Full detection includes the same eager DETR
consumer and a resident mask. Preprocessing and pinning occur before timing.
We checked pixel bits, strides, device, masks, logits and boxes on every call.

### Assembly return

| Pair and memory | p50 in µs | Paired Δ | 95% CI for p50 Δ | Faster (p50) | p95 in µs | Paired Δ | Faster (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 1,300.8 / 1,206.5 | -7.58% | [-10.35, -4.08] | 7/7 | 1,773.5 / 1,615.5 | -0.25% | 4/7 |
| 0 pinned | 849.1 / 799.4 | -7.63% | [-8.46, -6.38] | 7/7 | 995.1 / 892.9 | -10.27% | 7/7 |
| 1 pageable | 1,399.2 / 1,212.6 | -4.89% | [-10.75, -2.04] | 7/7 | 1,796.4 / 1,504.0 | -17.25% | 6/7 |
| 1 pinned | 924.4 / 868.7 | -6.52% | [-9.06, -5.80] | 7/7 | 1,027.2 / 996.6 | -3.37% | 5/7 |
| 2 pageable | 1,455.9 / 1,356.7 | -1.13% | [-9.34, +2.47] | 5/7 | 1,802.4 / 1,928.9 | -3.03% | 5/7 |
| 2 pinned | 932.8 / 845.5 | -9.09% | [-9.36, -4.96] | 7/7 | 1,022.1 / 936.4 | -4.82% | 6/7 |

### Assembly completion

| Pair and memory | p50 in µs | Paired Δ | 95% CI for p50 Δ | Faster (p50) | p95 in µs | Paired Δ | Faster (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 1,458.5 / 1,287.5 | -4.10% | [-9.26, +2.73] | 5/7 | 1,931.7 / 2,155.7 | +0.45% | 2/7 |
| 0 pinned | 916.1 / 867.3 | -6.68% | [-7.91, -4.77] | 7/7 | 1,040.1 / 1,298.6 | -13.87% | 5/7 |
| 1 pageable | 1,525.9 / 1,365.2 | -5.46% | [-12.43, -0.43] | 6/7 | 2,189.2 / 1,922.7 | -14.55% | 6/7 |
| 1 pinned | 1,013.2 / 959.4 | -5.40% | [-11.82, -4.22] | 7/7 | 1,179.0 / 1,161.5 | -9.79% | 5/7 |
| 2 pageable | 1,597.5 / 1,540.2 | -1.87% | [-7.15, +3.64] | 4/7 | 1,899.3 / 2,349.8 | +2.71% | 3/7 |
| 2 pinned | 1,032.7 / 973.7 | -5.55% | [-10.53, -4.03] | 7/7 | 1,530.5 / 1,211.1 | -7.69% | 5/7 |

### Full detection return

| Pair and memory | p50 in µs | Paired Δ | 95% CI for p50 Δ | Faster (p50) | p95 in µs | Paired Δ | Faster (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 28,462.8 / 29,301.6 | +1.87% | [+0.69, +2.68] | 1/7 | 34,525.9 / 33,712.6 | -0.94% | 4/7 |
| 0 pinned | 28,265.8 / 27,927.8 | -1.20% | [-2.40, -0.10] | 6/7 | 31,586.6 / 32,133.3 | -1.37% | 4/7 |
| 1 pageable | 28,522.9 / 28,934.4 | +0.94% | [-1.27, +1.88] | 2/7 | 32,193.3 / 32,370.6 | +7.23% | 1/7 |
| 1 pinned | 27,915.3 / 28,244.9 | +0.80% | [-1.81, +7.42] | 3/7 | 34,546.1 / 35,057.4 | +1.95% | 3/7 |
| 2 pageable | 28,634.4 / 28,453.1 | -2.47% | [-3.39, -0.16] | 6/7 | 33,920.3 / 34,875.9 | -9.16% | 5/7 |
| 2 pinned | 27,728.4 / 27,922.9 | +0.97% | [-11.79, +1.72] | 2/7 | 33,135.3 / 31,063.2 | -0.81% | 4/7 |

### Full detection completion

| Pair and memory | p50 in µs | Paired Δ | 95% CI for p50 Δ | Faster (p50) | p95 in µs | Paired Δ | Faster (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 120,615.4 / 119,530.9 | +0.14% | [-0.90, +0.27] | 3/7 | 125,080.3 / 124,312.7 | -0.59% | 5/7 |
| 0 pinned | 122,023.6 / 121,422.0 | -0.11% | [-0.49, +0.15] | 5/7 | 125,919.6 / 126,295.9 | +0.02% | 3/7 |
| 1 pageable | 123,789.8 / 122,294.3 | +0.05% | [-0.91, +2.22] | 3/7 | 130,608.4 / 132,569.4 | +0.25% | 3/7 |
| 1 pinned | 122,184.2 / 122,185.5 | -0.12% | [-0.30, +0.15] | 5/7 | 124,489.9 / 124,427.9 | +0.14% | 2/7 |
| 2 pageable | 123,043.0 / 121,745.2 | -0.57% | [-1.32, +0.03] | 5/7 | 128,924.5 / 128,936.1 | +0.01% | 3/7 |
| 2 pinned | 121,702.9 / 121,774.8 | -0.13% | [-0.41, +0.58] | 4/7 | 124,099.0 / 124,944.9 | -0.61% | 5/7 |

### Assembly completion against external controls

| Pair and memory | Inductor p50 | Keep p50 | Prepared p50 | Δ vs Inductor | Δ vs Keep |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 1270.7 | 1334.4 | 1287.5 | +6.03% | +1.64% |
| 0 pinned | 821.5 | 899.0 | 867.3 | +2.75% | -1.47% |
| 1 pageable | 1481.2 | 1372.3 | 1365.2 | +4.08% | +0.65% |
| 1 pinned | 941.9 | 929.2 | 959.4 | -0.53% | -1.13% |
| 2 pageable | 1394.4 | 1416.9 | 1540.2 | +9.93% | +12.72% |
| 2 pinned | 889.7 | 925.2 | 973.7 | +4.32% | +1.29% |

### First invocation and memory

| Pair and memory | First assembly in µs | Paired Δ | Bind in µs | Bind payback in calls | Peak bytes (B1 → prepared) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 142,992.4 / 141,803.3 | +6.38% | 27.8 | 1 | 56,130,560 → 56,130,560 |
| 0 pinned | 153,146.5 / 159,169.0 | -1.20% | 38.4 | 1 | 56,130,560 → 56,130,560 |
| 1 pageable | 152,267.2 / 150,054.5 | -2.45% | 24.7 | 1 | 57,666,048 → 57,666,048 |
| 1 pinned | 160,624.6 / 173,891.0 | +11.53% | 27.3 | 1 | 57,666,048 → 57,666,048 |
| 2 pageable | 148,847.6 / 145,695.9 | -2.57% | 23.3 | 1 | 57,842,176 → 57,842,176 |
| 2 pinned | 144,616.7 / 158,794.2 | +3.36% | 23.9 | 1 | 57,842,176 → 57,842,176 |

The first assembly call includes compilation with reusable disk caches.
The binding timer covers only preparation of the extra placement object.
The first binding in each process includes lazy imports (median 3.09 ms).
The other 77 bindings took a median 25.1 µs. Divide the median bind time
by the median paired saving in completed assembly p50 (32.8–65.2 µs),
rounding up. A typical subsequent bind pays back in one call. Including
the first import instead gives an estimated 48–95 calls. These estimates
assume the observed saving persists. On a slower or unchanged pair there
is no payback. First-call differences also include compiler cache and
initialization order. Using the median paired first-call excess instead
gives 179, 0, 0, 256, 0 and 86 additional calls in table order, where zero
means the prepared first call was already faster.

No compact allocation survives in the binder. B1 still allocates one
flat backing per call, plus the final batch. There is no host staging,
lease pool or retained output. Peak counts use Torch's CUDA allocator
and exclude driver allocations and CPU metadata.

## What changed on the host

Each handle holds three checked tensor specifications. The runtime checks
all live spans before submission, retains the tensor owners and releases
the GIL for blocking execution. Each call still performs the graph guards,
dispatch, handle lookup, allocation and counter updates. Both paths cross
into native placement once. There are no group requests, reports or report
conversions on this path.

[The host probes](host.json) observed 40 calls per variant and case after
compilation. Each incumbent call constructed one Python descriptor and
three storage views. Prepared constructed zero of either. The generated
Triton source and launch matched byte for byte within each case. The
following instrumented medians include probe overhead, including counting
the Python constructions. The first interval starts at op entry and ends
at the native binding. The second starts when that binding returns.

| Pair and memory | Op entry to native (µs) | Native return to op return (µs) |
| --- | ---: | ---: |
| 0 pageable | 104.3 → 40.0 | 27.2 → 24.4 |
| 0 pinned | 121.9 → 39.2 | 25.9 → 23.6 |
| 1 pageable | 143.1 → 52.7 | 29.3 → 25.0 |
| 1 pinned | 95.1 → 38.8 | 24.4 → 22.9 |
| 2 pageable | 90.5 → 40.7 | 26.3 → 25.1 |
| 2 pinned | 93.8 → 38.4 | 25.4 → 24.5 |

## CUDA activity

[Nsight Systems samples](trace.csv) cover 40 warm calls per arm and case.
Zero tensor/storage times in the CSV indicate uninstrumented controls.
Both B1 variants made two compact H2Ds of the expected sizes on the layout
stream, waited once and launched one fused layout kernel. The table shows
medians in µs. The first column of times gives the prepared tensor and
storage NVTX ranges. The remaining columns show B1 → prepared. Time to
the first copy API starts at the measured range boundary, including the
initial synchronization. The wait-to-launch gap ends at host kernel launch.
CUDA API and device times overlap.

| Pair and memory | Tensor + storage checks | To first copy API | Copy APIs | Wait API | Wait return to launch | H2D active | Layout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 pageable | 2.88 + 1.17 | 547.9 → 389.9 | 949.5 → 974.9 | 47.3 → 52.0 | 66.3 → 60.1 | 867.2 → 869.6 | 52.1 → 56.4 |
| 0 pinned | 2.94 + 1.02 | 439.4 → 358.2 | 30.2 → 29.3 | 529.6 → 530.9 | 55.2 → 51.8 | 505.8 → 505.8 | 52.0 → 43.0 |
| 1 pageable | 2.83 + 1.00 | 348.6 → 323.1 | 1056.5 → 1048.1 | 61.4 → 55.3 | 52.4 → 51.1 | 947.8 → 904.3 | 44.3 → 64.0 |
| 1 pinned | 2.21 + 0.81 | 355.0 → 260.9 | 27.8 → 27.4 | 586.0 → 590.1 | 49.0 → 43.6 | 563.6 → 563.5 | 41.7 → 42.0 |
| 2 pageable | 2.84 + 1.14 | 384.9 → 307.3 | 1013.5 → 1041.0 | 62.6 → 54.7 | 55.6 → 51.8 | 915.7 → 904.5 | 53.3 → 59.7 |
| 2 pinned | 2.14 + 0.84 | 316.9 → 260.2 | 26.6 → 25.8 | 604.2 → 593.8 | 47.5 → 43.8 | 570.2 → 570.3 | 44.1 → 42.4 |

The first copy API started 26–158 µs earlier. Active pinned copy time
changed by at most 0.1 µs at the displayed precision. The remaining
wait-to-launch gap includes dispatch return, counters and wrapper work.

**Tail variability.** For pinned pair 0 the seven completion p95 changes
were −14.27%, −13.87%, +3.75%, +57.51%, −21.03%, −12.87% and −25.95%.
In the separate trace, active H2D p95 was 522.8 → 522.2 µs, copy API p95
was 70.1 → 77.8 µs and stream wait p95 was 589.5 → 554.1 µs. This trace
did not reproduce the large regression. For pageable pair 2, copy API p95
rose from 1,530 to 1,760 µs and active H2D p95 from 1,397 to 1,573 µs.
Variation extends into the transfer itself. With only 20 timed blocks
per process, the second slowest call determines p95. The separate traces
cannot identify the cause of an individual unprofiled outlier.

## Registration experiment

[The diagnostic C++ operator](Register.cpp) replaces only the entry used by
the already compiled B1 wrapper. It calls the same Python body, including the
handle lookup, allocation, native bridge and counters. This measures changing
registration while preserving that Python handoff. A fully native operator
with a second handle registry would be a different experiment. The probe
counts C++ entries and checks one compilation, two uploads and exact pixels
per execution. The production op retains its fake and autograd registrations.

Three fresh processes used five warmups and 40 randomized pairs per case
on the same handle. The values show custom op → C++ registration in µs
with the median paired latency change. See [per-process values](registration.csv).

| Pair and memory | Return p50 (Δ) | Return p95 (Δ) | Completion p50 (Δ) | Completion p95 (Δ) |
| --- | ---: | ---: | ---: | ---: |
| 0 pageable | 1,181.6 → 1,121.8 (-5.47%) | 1,541.9 → 1,500.2 (-2.70%) | 1,331.4 → 1,283.8 (-3.39%) | 2,117.2 → 1,793.7 (+0.38%) |
| 0 pinned | 798.8 → 775.4 (-2.20%) | 967.3 → 956.1 (+3.43%) | 884.8 → 854.4 (-3.16%) | 1,530.5 → 1,750.0 (+14.34%) |
| 1 pageable | 1,289.1 → 1,364.9 (+3.55%) | 1,705.2 → 1,741.0 (+7.46%) | 1,442.1 → 1,492.3 (+2.95%) | 2,422.8 → 2,417.3 (+1.03%) |
| 1 pinned | 862.4 → 844.0 (-2.11%) | 1,055.7 → 1,050.0 (-7.07%) | 991.0 → 928.0 (-3.10%) | 1,822.1 → 1,801.9 (+0.23%) |
| 2 pageable | 1,320.6 → 1,338.0 (+0.78%) | 1,702.8 → 1,816.6 (+8.39%) | 1,443.3 → 1,546.3 (+7.48%) | 2,176.0 → 2,462.6 (+13.17%) |
| 2 pinned | 855.2 → 858.6 (+0.02%) | 1,108.9 → 1,029.1 (-7.19%) | 974.7 → 964.0 (-1.10%) | 1,586.3 → 1,586.0 (-10.54%) |

Keep the existing custom op. C++ registration improved pinned completion
p50 by 1.10–3.16%, but pageable p50 ranged from a 3.39% improvement to
a 7.48% regression. Completion p95 rose in five of six cases. Three
processes give limited evidence for a production registration change.

## Reproduce

The [timed revision](https://github.com/JueonPark/sym/tree/a31aec23068be9d15cc199a0bfbc622a45a2a0e9)
ran in Release mode on an RTX 4070 Ti SUPER and Ryzen 7 7800X3D under WSL2
with Torch 2.14.0+cu126, eight Torch threads and a nondefault stream.
Use the [DETR assets and compiler environment](../issue430/README.md)
and a CUDA build with `RELOC_ENABLE_TORCH_EXT=ON`. Set `COCO` to the
directory containing `val2017` and `annotations`. Run the following from
the PR checkout with an unused output directory.

```sh
out=build/placement-study
python -m bench.issue459.placement collect "$out" --assets "$COCO"
python -m bench.issue459.placement replay "$out" > "$out/timing.json"
python -m bench.issue459.export "$out" "$out/tables"
python -m bench.issue459.activity wrappers "$COCO" --output "$out/wrappers" > "$out/host.json"
for seed in 460 461 462; do
    python -m bench.issue459.registration "$COCO" --seed "$seed" > "$out/reg$seed.json"
done
```

For the separate Nsight run, point `PYTHONPATH` at the corresponding
`RELOC_ENABLE_NVTX=ON` build. Keep the same compiler executables.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/activity" python -m bench.issue459.activity collect "$COCO"
python -m bench.issue459.activity report "$out/activity.sqlite" > "$out/trace.json"
```
