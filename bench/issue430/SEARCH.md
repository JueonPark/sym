# Where should DETR keep intact Inductor?

[Part 4 of the #430 plan](https://github.com/JueonPark/sym/issues/430#issuecomment-8204183503)
extends the [A/A controls](README.md) and the [direct variants](GEOMETRY.md).
The study compares completed assembly and complete detection separately.
It changes no runtime defaults.

**Keep intact Inductor on these inputs.** None of the 160 direct
comparisons beat both original compilations by paired median. None
reached 2%, 3% or 5% even against the primary reference alone. Sym
can pass the original graph to Inductor after matching a stack. That
route preserved the CUDA work and added a median 8.1 µs across the ten
conditions tested. Direct placement reduced the assembly allocation
peak on every input, with no reduction in the full detector peak.

## Study design

The [frozen matrix](https://github.com/JueonPark/sym/blob/bc17b4f458d5d383c540f8bf5791d3775df1e116/bench/issue430/search.py)
uses 38 COCO val2017 images. Pairs 0–2 reproduce #426, 3 reverses 0
and 4–11 extend the search. Confirmation pairs 12–19 use disjoint
images. The nine paths and thresholds were fixed before collection.
Every pair ran with pageable and pinned inputs. Pinning happened before
measurement. The mask was already on CUDA.

The primary reference A and repeat A each compile the original FX graph
with Inductor. C1 initializes the full output and issues six 2D copies.
C2 clears only padding. C3 retains the full initialization and issues
one copy per image. The combined path (Both) applies C2 and C3. The two
staged controls and eager ran in every block. Staging was capped at
32 MiB per backend.

Each of seven fresh processes ran one setup call, three warm-ups and
20 randomized blocks per case on a nondefault stream with synchronized
boundaries. The 63,000 warm samples cover 40 assembly and 10 detection
cases. Two processes finished on December 30 and five on December 31,
2026 (KST). One interrupted process wrote no results and restarted from
its assigned seed. The target fingerprints, inputs and revision matched.

### How to read the results

Compute p50 and nearest-rank p95 within each process. Tables give the
median of those values in ms. Positive gain means the candidate finished
sooner. Compute `100 × (reference − candidate) / reference` on paired
process medians before aggregation. A 95% percentile interval uses
10,000 paired resamples of seven process gains. Cases share processes.
Intervals are per comparison and do not correct for multiple testing.

For a **2%** or **3%** assembly result the median gain must reach that
threshold against both controls, exceed the median absolute A/A gap
and have a positive lower interval bound and at least six wins out of
seven against each control. The raw columns count only the median
against A. A 5% gain is reported descriptively for this wider search.

| Set | Input | Comparisons | Faster | ≥2% slower | Raw ≥2% | Raw ≥3% | Raw ≥5% | Passed 2% | Passed 3% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exploration | Pageable | 48 | 0 | 47 | 0 | 0 | 0 | 0 | 0 |
| Exploration | Pinned | 48 | 0 | 47 | 0 | 0 | 0 | 0 | 0 |
| Held out | Pageable | 32 | 0 | 32 | 0 | 0 | 0 | 0 | 0 |
| Held out | Pinned | 32 | 2 | 28 | 0 | 0 | 0 | 0 | 0 |

## Assembly by shape

The table shows the strongest of the four direct paths by median paired
gain against A for each input. The adjacent column compares that same
path with repeat A. These are retrospective maxima. Selecting the winner
on these samples can overstate the improvement. The [archive](#reproduce)
includes every path, loss and interval in `reports/search.csv`.

| Pair | Image sizes (H×W) | Padding | Pageable | vs A | vs repeat | Pinned | vs A | vs repeat |
|---:|---|---:|---|---:|---:|---|---:|---:|
| 0 | 1333×512, 331×1333 | 68.4% | Both | -7.96% | -7.66% | Both | -7.91% | -7.50% |
| 1 | 1333×597, 342×1333 | 64.8% | C3 | -67.18% | -67.59% | Both | -8.29% | -7.04% |
| 2 | 1333×598, 352×1333 | 64.4% | C3 | -34.26% | -35.56% | Both | -7.48% | -8.11% |
| 3 | 331×1333, 1333×512 | 68.4% | Both | -8.37% | -8.61% | Both | -9.45% | -7.67% |
| 4 | 800×800, 800×800 | 0.0% | Both | -1.92% | -2.02% | Both | -2.30% | -2.34% |
| 5 | 800×1066, 800×1066 | 0.0% | Both | -2.12% | -3.75% | Both | -0.73% | -1.17% |
| 6 | 800×1200, 800×1207 | 0.3% | Both | -5.34% | -3.94% | Both | -3.45% | -3.12% |
| 7 | 800×1000, 800×1066 | 3.1% | C3 | -3.34% | -5.62% | Both | -5.66% | -4.94% |
| 8 | 1066×800, 800×1200 | 29.1% | Both | -2.31% | -2.36% | C2 | -6.43% | -5.42% |
| 9 | 1333×750, 750×1333 | 43.7% | C3 | -22.65% | -19.98% | C2 | -3.90% | -4.56% |
| 10 | 666×1333, 800×1280 | 10.4% | C3 | -7.57% | -7.10% | Both | -4.08% | -3.61% |
| 11 | 800×839, 842×800 | 4.8% | Both | -5.89% | -3.92% | Both | -8.43% | -5.32% |
| 12 | 1066×800, 1066×800 | 0.0% | C3 | -2.89% | -0.48% | Both | +0.18% | -0.14% |
| 13 | 800×1024, 800×1024 | 0.0% | Both | -2.98% | -3.44% | Both | +0.14% | -1.14% |
| 14 | 800×800, 800×1024 | 10.9% | Both | -5.02% | -4.24% | Both | -6.93% | -5.75% |
| 15 | 1000×800, 800×1000 | 20.0% | Both | -10.26% | -8.83% | Both | -6.79% | -6.45% |
| 16 | 1200×800, 800×1200 | 33.3% | Both | -5.04% | -3.10% | Both | -2.20% | -3.99% |
| 17 | 1333×673, 527×1333 | 55.0% | C3 | -48.96% | -48.25% | Both | -3.53% | -5.10% |
| 18 | 666×1333, 800×800 | 28.4% | C3 | -7.58% | -11.00% | Both | -6.25% | -6.26% |
| 19 | 1333×750, 1280×800 | 5.1% | C3 | -21.22% | -23.80% | C2 | -4.11% | -3.34% |

Only two of 160 direct comparisons beat A, both with pinned, equal
images and padding-only initialization plus coalesced copies. Each
won four of seven processes. On pair 12, the 95% interval was −1.02%
to +0.87%. On pair 13, it was −1.87% to +2.23%. Both lost to repeat A.
The absolute A/A median gap itself reached 2% on three of 40 inputs.

Of the 160 comparisons, 154 were at least 2% slower than A and 146
had a negative upper interval bound. The best paired gains of the
separate and combined staged controls were −50.39% and −34.78%.
Pinning narrowed the gap substantially on some mixed shapes. The
best direct path on pair 1 went from 67.18% slower to 8.29% slower.
Reversing pair 0 did not change the recommendation.

<details>
<summary>Assembly p50/p95 in ms for the five pairs also used for detection</summary>

| Pair | Input | A | Repeat A | C1 | C2 | C3 | Both |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Pageable | 1.083/1.502 | 1.069/1.472 | 1.315/1.898 | 1.279/1.822 | 1.136/1.512 | 1.191/1.522 |
| 0 | Pinned | 0.817/0.952 | 0.856/0.970 | 0.898/1.030 | 0.882/0.969 | 0.896/1.009 | 0.878/1.048 |
| 13 | Pageable | 1.470/1.958 | 1.477/2.002 | 1.697/2.228 | 1.628/1.912 | 1.542/1.977 | 1.491/1.910 |
| 13 | Pinned | 1.028/1.128 | 1.048/1.120 | 1.085/1.174 | 1.036/1.067 | 1.071/1.203 | 1.013/1.060 |
| 14 | Pageable | 1.336/1.730 | 1.334/1.743 | 1.458/1.970 | 1.525/2.023 | 1.397/1.843 | 1.388/1.873 |
| 14 | Pinned | 0.909/1.017 | 0.905/1.042 | 0.989/1.073 | 0.966/1.100 | 0.987/1.078 | 0.985/1.067 |
| 15 | Pageable | 1.488/1.951 | 1.491/1.930 | 1.705/2.234 | 1.680/2.319 | 1.604/2.227 | 1.567/1.884 |
| 15 | Pinned | 0.991/1.105 | 0.982/1.100 | 1.071/1.166 | 1.062/1.164 | 1.068/1.121 | 1.058/1.119 |
| 17 | Pageable | 1.519/2.042 | 1.533/1.761 | 2.596/3.055 | 2.539/3.231 | 2.213/2.879 | 2.268/2.786 |
| 17 | Pinned | 1.064/1.210 | 1.050/1.240 | 1.115/1.232 | 1.102/1.246 | 1.100/1.275 | 1.098/1.229 |

</details>

## Complete detection

The same eager DETR model consumes every assembled batch. The five
preselected pairs cover the original extreme aspect ratio, equal
shapes, low, medium and high padding. The table follows the assembly
choice above. The detector passes when the lower bound of its paired
p50 gain and median paired p95 gain are both at least −1% against each
intact control. The 1% margin is a local study assumption.

| Pair | Input | A p50/p95 | Path | Path p50/p95 | Gain vs A | 95% interval | p95 gain | Pass |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 0 | Pageable | 89.101/96.698 | Both | 89.309/95.502 | -0.21% | -0.27% to +0.02% | -0.08% | Pass |
| 0 | Pinned | 88.557/89.750 | Both | 89.017/89.830 | -0.25% | -0.53% to +0.10% | -0.05% | Pass |
| 13 | Pageable | 37.244/44.297 | Both | 38.089/43.919 | -0.68% | -2.27% to +0.69% | +0.45% | Fail |
| 13 | Pinned | 37.051/43.188 | Both | 36.862/42.299 | +0.32% | -0.06% to +1.03% | -0.23% | Fail |
| 14 | Pageable | 39.967/45.140 | Both | 38.100/44.260 | -0.01% | -0.28% to +0.52% | -1.36% | Fail |
| 14 | Pinned | 36.771/43.331 | Both | 36.704/43.332 | +0.46% | -0.47% to +2.07% | -2.43% | Fail |
| 15 | Pageable | 45.810/46.852 | Both | 46.099/46.928 | -0.17% | -0.33% to -0.03% | -0.47% | Pass |
| 15 | Pinned | 48.423/49.430 | Both | 45.718/49.342 | -0.23% | -0.72% to +0.40% | +0.21% | Pass |
| 17 | Pageable | 90.522/99.136 | C3 | 90.859/98.930 | -1.50% | -2.05% to -0.81% | -1.19% | Fail |
| 17 | Pinned | 89.259/97.436 | Both | 89.775/98.204 | -0.12% | -0.68% to +0.01% | -0.54% | Pass |

The direct variant with the best paired assembly gain met this criterion
on five of ten requests. Across all variants, C1 and C2 each passed
four. C3 and Both each passed five. A failed check can reflect
uncertainty. For example, on pinned pair 13, Both improved median p50
by 0.32% versus A, but its p95 regressed by 2.22% versus repeat A.
The four other held-out pairs have assembly results only.

## Calling Inductor through Sym

A separate [forced choice](keep_fx.py) lets Sym match the stack, then
declines the entire rewrite before registering a transfer. This leaves
both uploads, both pads and the stack available to Inductor. Disabling
stack folding alone would still allow two separate transfer rewrites.
The benchmark checks graph equality, one Inductor compilation per case,
all 24 executions through Inductor and zero native calls, handles and
fallbacks. Seven additional processes compare this route with A, repeat
A and eager. Any future planner would add its own decision cost.

| Pair | Input | A p50/p95 | Via Sym p50/p95 | Added µs | Gain vs A | 95% interval | vs repeat | A/A |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Pageable | 1.042/1.325 | 1.056/1.442 | +15.1 | -1.45% | -2.81% to +1.53% | +0.04% | -0.50% |
| 0 | Pinned | 0.759/0.885 | 0.761/0.864 | +5.0 | -0.66% | -1.04% to +0.19% | -0.34% | -0.25% |
| 13 | Pageable | 1.419/1.598 | 1.419/1.615 | +25.5 | -1.83% | -2.09% to +0.12% | -0.48% | +0.09% |
| 13 | Pinned | 1.001/1.112 | 0.999/1.118 | +7.5 | -0.69% | -1.78% to +0.65% | -0.90% | +0.12% |
| 14 | Pageable | 1.186/1.780 | 1.155/1.786 | +11.2 | -1.02% | -2.40% to +3.86% | +0.72% | -1.75% |
| 14 | Pinned | 0.894/0.997 | 0.897/0.978 | +2.6 | -0.29% | -0.49% to +0.61% | +0.18% | -0.07% |
| 15 | Pageable | 1.447/2.012 | 1.392/2.001 | -14.8 | +1.10% | -0.33% to +3.78% | +0.84% | +0.18% |
| 15 | Pinned | 0.962/1.067 | 0.972/1.119 | +8.7 | -0.90% | -1.31% to +0.08% | -0.22% | -0.80% |
| 17 | Pageable | 1.312/1.557 | 1.351/1.536 | +20.5 | -1.47% | -3.88% to -0.20% | -1.01% | -1.20% |
| 17 | Pinned | 0.980/1.095 | 0.990/1.112 | +6.0 | -0.61% | -0.95% to -0.04% | -0.96% | +0.39% |

The median of the ten paired latency differences was +8.1 µs, with
individual estimates ranging from −14.8 to +25.5 µs. Eight of ten
intervals versus A included zero. Both pair 17 intervals were negative.
The two intact runs themselves varied. The experiment measures the
complete backend call and cannot assign that difference to one Python
operation. The archive also includes first calls with compiler cache reuse.

All 30 warm delegated traces matched the intact controls on H2D bytes,
pinned bytes, copy count, kernel names and synchronization counts. Each
had two uploads and one kernel. The 24 padded cases retained
`triton_poi_fused_constant_pad_nd_stack_0` and the six equal-size cases
used `triton_poi_fused_stack_0`.

## CUDA activity

Separate Nsight runs captured three warm assembly calls per path and
input. The 1,080 search ranges and 120 delegation ranges are excluded
from latency results. Times below are medians in ms. Before measures
time to the first GPU upload from range start and can include host work,
initialization and profiler overhead. Active is the union of H2D intervals.
Span includes gaps. The final column counts stream synchronizations.
Two additional device synchronizations per range belong to the harness.

| Pair | Input | Path | H2D bytes | Copies | Before | Active | Span | Fill | Kernel | Syncs |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Pageable | A | 13,484,628 | 2 | 0.281 | 0.655 | 0.729 | 0.000 | 0.047 | 2 |
| 0 | Pageable | Both | 13,484,628 | 2 | 0.392 | 0.713 | 0.745 | 0.021 | 0.000 | 1 |
| 0 | Pageable | C3 | 13,484,628 | 2 | 0.501 | 0.723 | 0.752 | 0.033 | 0.000 | 1 |
| 0 | Pinned | A | 13,484,628 | 2 | 0.231 | 0.505 | 0.566 | 0.000 | 0.114 | 2 |
| 0 | Pinned | Both | 13,484,628 | 2 | 0.441 | 0.506 | 0.507 | 0.039 | 0.000 | 1 |
| 0 | Pinned | C3 | 13,484,628 | 2 | 0.500 | 0.505 | 0.507 | 0.061 | 0.000 | 1 |
| 13 | Pageable | A | 19,660,800 | 2 | 0.284 | 1.101 | 1.185 | 0.000 | 0.086 | 2 |
| 13 | Pageable | Both | 19,660,800 | 2 | 0.341 | 1.131 | 1.185 | 0.000 | 0.000 | 1 |
| 13 | Pageable | C3 | 19,660,800 | 2 | 0.391 | 0.911 | 0.952 | 0.024 | 0.000 | 1 |
| 13 | Pinned | A | 19,660,800 | 2 | 0.230 | 3.100 | 3.171 | 0.000 | 0.839 | 2 |
| 13 | Pinned | Both | 19,660,800 | 2 | 0.311 | 2.892 | 2.895 | 0.000 | 0.000 | 1 |
| 13 | Pinned | C3 | 19,660,800 | 2 | 0.466 | 2.894 | 2.896 | 0.125 | 0.000 | 1 |
| 17 | Pageable | A | 19,195,200 | 2 | 0.291 | 1.015 | 1.104 | 0.000 | 0.088 | 2 |
| 17 | Pageable | Both | 19,195,200 | 2 | 0.449 | 1.759 | 1.804 | 0.019 | 0.000 | 1 |
| 17 | Pageable | C3 | 19,195,200 | 2 | 0.453 | 1.660 | 1.703 | 0.059 | 0.000 | 1 |
| 17 | Pinned | A | 19,195,200 | 2 | 0.229 | 0.717 | 0.776 | 0.000 | 0.085 | 2 |
| 17 | Pinned | Both | 19,195,200 | 2 | 0.460 | 0.724 | 0.725 | 0.018 | 0.000 | 1 |
| 17 | Pinned | C3 | 19,195,200 | 2 | 0.433 | 0.724 | 0.725 | 0.045 | 0.000 | 1 |

- A used two compact copies and one kernel in all 120 ranges.
  C1 and C2 used six copies. C3 and Both used two. Direct paths sent
  exactly the same valid pixels as A without a compute kernel.
  The staged arms made four to nine pageable copies per call, even
  with pinned inputs, with an event synchronization per copy.
- On pinned pair 0, Both reduced the H2D span by 0.059 ms. Its first
  copy started 0.210 ms later than A. On pageable pair 17, C3 spent
  1.660 ms actively copying compared with A's 1.015 ms. With pinned
  sources those times converged, while the delay before upload remained.
  The data do not isolate the cost of row alignment or driver staging.
- Profiling can distort short intervals. On pinned pair 13 even A's
  profiled active time exceeded the unprofiled assembly latency.
  Use the synchronized unprofiled calls to rank paths.

## Memory and correctness

The final batch required 15,360,000–42,645,336 bytes. Direct paths used
no Sym host staging or native intermediate device storage. Compared
with A, median incremental Torch assembly peaks fell by 13,485,056 to
24,835,072 bytes. On pair 13 the peak halved from 39,321,600 to
19,660,800 bytes. For every detection case the direct paths and A
had the same median GPU peak, ranging from 465,307,648 to 1,222,125,568
bytes across cases. Torch allocator peaks exclude external driver storage.

At the primary 32 MiB cap, staged controls used 8–31 MiB peak live
and 8–31 MiB retained host staging. The following 1,440 probes used
fresh backends. Each limit applies to live and retained host staging
per backend. Neither the source tensors nor the required output count
against the staging cap.

| Host cap (MiB) | Direct passed | Staged passed | Staged refused |
|---:|---:|---:|---:|
| 4 | 160 | 0 | 80 |
| 8 | 160 | 4 | 76 |
| 9 | 160 | 4 | 76 |
| 18 | 160 | 56 | 24 |
| 32 | 160 | 80 | 0 |
| 64 | 160 | 80 | 0 |

All 960 direct probes succeeded. Of 480 staged probes, 256 hit the
native resource limit. In 24 of these the first image had already
been staged, four at 9 MiB and twenty at 18 MiB. No rejected request
was retried or included in timing. The full 32 MiB and 64 MiB matrices
succeeded. Increasing this budget cannot accelerate a direct path
that uses no staging.

No fallback occurred in the timing studies. Checks outside timing
verified FP32 pixel bits, shape, strides, device and the unchanged
mask. Logits and boxes matched the same eager detector within absolute
and relative tolerances of 1e-4.

## Recommendations

- **[#431](https://github.com/JueonPark/sym/issues/431)** should account
  for the intact fused kernel, actual source pinning, the time before
  the first upload and effective transfer span. Model pageable pitched
  copies separately. Equal payload and call counts did not predict
  equal completion time.
- **[#423](https://github.com/JueonPark/sym/issues/423)** should include
  the unmodified graph before any rewrite. Preserve both transfers and
  the join together. Charge the cost of entering the backend and of
  selecting a plan. Check resources for both images before committing
  to the first transfer. Prefer intact FX on these regimes, including pinned
  equal shapes. Test a memory-constrained assembly choice only when
  the temporary allocation changes feasibility for the caller.
- **[#401](https://github.com/JueonPark/sym/issues/401)** retains the
  default-policy decision. These measurements apply to one local
  target, blocking calls and an eager detector. They do not qualify
  asynchronous overlap or other devices.

## Reproduce

The [Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-444-detr-version-1)
contains paired process data, extracted CUDA events, budget probes,
five JSON reports and two CSV tables. Its SHA-256 is
`99407feef8515bfda3883a797a1e61a971e3b8465eeaabdc845d6a2557c72289`.
The manifest pins the collection and analysis commits. Set `data` to
the extracted directory. With CPU pyreloc and reloc_torch on
`PYTHONPATH`, run

```sh
output=$(mktemp -d)
python -m bench.issue430.replay "$data" "$output"
diff -r "$data/reports" "$output"
```

For fresh CUDA collection use the [#426 setup](../issue401/DETR.md#reproduce)
with the original COCO `val2017.zip` next to `val2017/` and `annotations/`.
The archive README includes versions and commands for the local RTX 4070
Ti SUPER, Ryzen 7 7800X3D, Torch 2.14.0+cu126 and CUDA 12.6. Set `PY`
to the interpreter and `COCO` to the parent directory.

```sh
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
out=$(mktemp -d)
"$PY" -m bench.issue430.search collect "$out/runs" --assets "$COCO"
"$PY" -m bench.issue430.keep_fx collect "$out/keep" --assets "$COCO"
"$PY" -m bench.issue430.budgets collect "$COCO" > "$out/probes.json"
for mode in search keep-fx; do
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/$mode" "$PY" -m bench.issue430.activity --"$mode" collect "$COCO"
  prefix=
  if [ "$mode" = keep-fx ]; then prefix=keep-; fi
  "$PY" -m bench.issue430.activity --"$mode" extract "$out/$mode.sqlite" > "$out/${prefix}ranges.json"
done
"$PY" -m bench.issue430.replay "$out" "$out/reports"
```
