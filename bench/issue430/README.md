# DETR assembly with intact Inductor

[PR 1 of the #430 plan](https://github.com/JueonPark/sym/issues/430#issuecomment-8204183503)
keeps the original Inductor graph as the primary reference (A).
On the three [#426 COCO pairs](../issue401/DETR.md), both existing Sym
paths took longer than A in every process at both endpoints. A second
compilation of A shows how much the same code can vary. The
[C1 comparison](DIRECT.md) adds direct H2D into a zeroed final batch.
The [C2 and C3 comparison](GEOMETRY.md) isolates padding-only fill and
one upload per image, then measures both together.
The [COCO search and delegation study](SEARCH.md) covers 20 pairs with
both pageable and pinned inputs and measures the cost of passing an
unchanged stack through Sym to Inductor.
This study makes no placement decisions and changes no runtime defaults.

## Local results on 2026-12-30

Each cell gives **p50 / p95 in ms**. Compute both within each process
(nearest rank for p95) and report their medians across seven fresh
processes. Pixels ends at the completed CUDA batch. Detection includes
the same eager DETR model in every arm. Separate leaves stack in Inductor.
Combined writes the two padded images into the final batch.

| Endpoint | Pair | A | Repeat A | Separate | Combined | Eager |
|---|---:|---:|---:|---:|---:|---:|
| Pixels | 0 | 1.123 / 1.261 | 1.124 / 1.361 | 4.270 / 5.337 | 3.984 / 4.773 | 1.242 / 1.502 |
| Pixels | 1 | 1.270 / 1.569 | 1.196 / 1.600 | 4.426 / 5.669 | 4.083 / 5.345 | 1.374 / 1.869 |
| Pixels | 2 | 1.269 / 1.684 | 1.253 / 1.448 | 4.507 / 5.637 | 4.063 / 5.051 | 1.419 / 1.659 |
| Detection | 0 | 92.133 / 92.904 | 92.186 / 93.118 | 96.388 / 97.403 | 95.440 / 97.023 | 92.134 / 93.082 |
| Detection | 1 | 92.190 / 93.032 | 92.466 / 93.407 | 96.485 / 97.751 | 95.937 / 97.106 | 92.062 / 93.445 |
| Detection | 2 | 92.313 / 93.595 | 92.279 / 93.334 | 95.979 / 97.547 | 95.775 / 97.449 | 92.399 / 93.448 |

### How often did identical paths differ by 2–3%?

For each process compute `100 × (p50_A − p50_repeat) / p50_A`.
Positive favors the repeat. Take the median of those paired differences.
Ratios of the table medians can give a different answer. Resample the
seven process differences with replacement 10,000 times using seed 430
for a percentile interval on the median. Counts include both signs.

| Endpoint | Pair | Paired median | 95% interval | Absolute ≥2% | Absolute ≥3% |
|---|---:|---:|---:|---:|---:|
| Pixels | 0 | +1.75% | −1.41% to +3.18% | 4/7 | 3/7 |
| Pixels | 1 | +0.70% | −3.00% to +1.83% | 3/7 | 2/7 |
| Pixels | 2 | +1.82% | +0.76% to +2.21% | 2/7 | 1/7 |
| Detection | 0 | +0.03% | −0.39% to +0.19% | 0/7 | 0/7 |
| Detection | 1 | −0.30% | −0.44% to +0.33% | 0/7 | 0/7 |
| Detection | 2 | +0.04% | −0.31% to +0.24% | 0/7 | 0/7 |

**A single 2% observation is weak evidence.** Assembly differences reached
2% in 9 of 21 pair/process comparisons and 3% in 6 of 21. The three pairs
share each process. Even the positive interval on pair 2 comes from identical
paths. Seven processes give a coarse estimate on one machine. Check any
candidate against both A controls, look for consistent gains on fresh data
and report 2% and 3% separately. Revisit 5% after expanding the search.
Assembly took roughly 1.2% of pair 0 detection time, so check detector
non-inferiority separately.

## Transfer and memory checks

A separate Nsight Systems run captured three warm assembly calls per arm
and pair. The table gives pair 0 medians. Active time is the union of
H2D intervals. Span includes gaps between the first start and last end.
Profiler times are independent of the latency table.

| Arm | H2D bytes | Copies | Active ms | Span ms | Kernels |
|---|---:|---:|---:|---:|---:|
| A | 13,484,628 | 2 | 0.859 | 0.954 | 1 |
| Repeat A | 13,484,628 | 2 | 1.050 | 1.191 | 1 |
| Separate | 42,645,336 | 9 | 2.851 | 4.843 | 1 |
| Combined | 42,645,336 | 9 | 2.888 | 4.734 | 0 |
| Eager | 13,484,628 | 2 | 1.042 | 1.300 | 5 |

Both intact compilations sent 15,020,244 and 15,196,200 bytes on pairs 1
and 2 respectively. Both Sym paths sent 42,645,336 bytes on every pair.
The latency replay derives payloads from geometry for A and eager and
from native staging counters for Sym. The profiler replay verifies actual
CUDA traffic in all 45 ranges using runtime correlation IDs.

Each Sym arm used 21 MiB peak live and retained host staging under a
32 MiB cap per arm. Each invocation made two staging requests. The timing
runs recorded 3,024 native region executions including setup and warm-up,
with zero fallbacks. Pair 0 median incremental Torch CUDA peaks were
56,130,560 bytes for A, 85,291,008 for separate and 42,645,504 for
combined. All three reached 1,221,332,480 bytes with detection. Torch
peaks include the output and exclude native staging.

## Reproduce

The [Wiki package and CPU replay instructions](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-441-detr-version-1)
include the seven raw runs, extracted CUDA ranges, both summaries and
checksums. Archive SHA-256 is
`0dbb07406ed9d6eca895cd9584991a12647f53ab461d79f1ca0f1eef37dd0983`.
Timing used [5a9d260](https://github.com/JueonPark/sym/tree/5a9d2606805102e50d774a7477281a9e61badddc).
The manifest also pins the profiler and replay revision.

This run used a Ryzen 7 7800X3D, RTX 4070 Ti SUPER, WSL2, CUDA 12.6,
Torch 2.14.0+cu126 and eight threads. The two intact arms each call
`torch.compile` with their own capture callback and the same static
fullgraph inputs. Compiler caches can persist. Each endpoint records
the first call separately, warms up three times and times 20 randomized
blocks with device synchronization on either side. A nondefault stream
carries the work. Preprocessed FP32 CHW images are pageable and the mask
is already on CUDA. Checks outside timing require identical pixel bits,
shape, strides, dtype and device, an unchanged mask and matching logits
and boxes with absolute and relative tolerances of 1e-4.

For fresh data use the [#426 environment and assets](../issue401/DETR.md).
Set `COCO` to the parent of `val2017` and `annotations`. From the repo root run

```sh
out=$(mktemp -d)
export OMP_NUM_THREADS=8
python -m bench.issue430.baseline collect "$out" --assets "$COCO"
python -m bench.issue430.baseline replay "$out" > "$out/summary.json"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
  -o "$out/assembly" python -m bench.issue430.activity collect "$COCO"
python -m bench.issue430.activity extract "$out/assembly.sqlite" > "$out/ranges.json"
python -m bench.issue430.activity report "$out/ranges.json" > "$out/activity.json"
```
