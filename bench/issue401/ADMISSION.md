# Opt-in static D2H graph admission

[#408](https://github.com/JueonPark/sym/issues/408) applies a completed-cost
comparison before FX mutation. See the [backend contract](../../docs/completed-cost-evaluator.md#apply-a-static-d2h-decision)
for the opt-in, diagnostics, cache and guards. The default remains the
#400 heuristic. Neither this policy nor transparent lowering is qualified
for default rollout.

## Local result on 2026-12-28

Tested on a GeForce RTX 4070 Ti SUPER and Ryzen 7 7800X3D under WSL2,
Torch 2.14.0+cu126 and Triton 3.8.0. Replayed all 161 real decisions
(140 conversion and 21 request registrations). No unexpected fallback,
wire discrepancy, numerical error or live output reuse was observed.
[#415](https://github.com/JueonPark/sym/issues/415) covers a second machine.

### Warm conversion results

All 112 held-out decisions kept the original graph without a D2H handle.
Exact coverage was 0/8 under each policy. Each cell below gives the median
and nearest-rank p95 across cases. With eight cases, p95 is the maximum.

| Held-out budget | Actual total regret | Signed loss (µs) | Heuristic path-only regret |
|---|---:|---:|---:|
| Full | 3.70% / 84.64% | 10.61 / 237.78 | 9.27% / 94.41% |
| Limited | 1.66% / 53.71% | 4.55 / 150.88 | 42.68% / 117.01% |

Both meet the 10% median target and **miss the 20% p95 target**. The
worst case for both was 48×80, GPU-first, scale 127. The full arm took
519 µs [186, 730] versus intact Inductor's 281 µs [167, 710]. Both ran
the original FX chain. The process ranges overlap substantially. Assigning
the original arm's timing to every decline would hide that variation.
Full admission also missed faster Triton paths on both 512×960 CPU-first
cases. These samples do not support attributing every difference to policy
overhead.

All matched 1088×1920 CPU-first controls had baseline evidence. Full
admission selected pageable Triton at cut 5. Limited admission declined
with `insufficient_gain`. The table shows the full controls. The horizon
counts the first call and assumes subsequent savings repeat.

| Scale | Intact (µs) | Forced best (µs) | Automatic (µs) | Path-only regret | Cold premium (ms) | Break-even calls |
|---|---:|---:|---:|---:|---:|---:|
| 127 | 1594.8 | 915.1 | 957.6 | 4.64% | 30.87 | 50 |
| 255 | 2722.3 | 1866.5 | 1953.0 | 4.63% | 37.55 | 50 |

### Model plus conversion

Across 3,360 timed requests, the observed median process p95 values
were as follows, in ms. The last three columns compare both experimental
arms with compatibility under the conditional pooled bound described below.

| Output | Intact | Compatibility | Admission | Transparent | Admission upper Δ | Transparent upper Δ | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32×32 | 69.378 | 72.824 | 80.354 | 74.077 | 17.297 | 34.823 | 3.641 |
| 512×960 | 110.953 | 108.871 | 116.904 | 119.744 | 14.657 | 17.174 | 5.408 |
| 1088×1920 | 211.609 | 210.635 | 210.655 | 210.837 | 0.714 | 0.569 | 10.538 |

At 32×32 the comparison lacked sufficient gain. At 512×960 it lacked
baseline evidence. At 1088×1920 it executed the same Triton implementation
as compatibility. Only the largest size was within the margin for both
experimental arms, including the process-level check. Against intact FX,
the admission upper deltas were 22.293, 16.681 and −0.190 ms. The study
does not establish a request-level benefit across sizes.

### Safety and incremental overhead

Each separately profiled conversion performed exactly one blocking D2H
copy. The retained, Triton, staged Torch and transparent controls copied
131,072, 65,536, 262,144 and 65,536 bytes respectively and launched
0, 1, 4 and 1 GPU kernels at each scale. The transparent arm passed the
byte and ownership checks. Its request results leave it outside admission.

| Selected control | Scale | Incremental median (µs) | p95 (µs) |
|---|---:|---:|---:|
| Triton cut 5 | 127 | 4.71 | 6.41 |
| Triton cut 5 | 255 | 4.76 | 6.18 |
| Torch cut 4 | 127 | 4.23 | 10.71 |
| Torch cut 4 | 255 | 4.34 | 9.50 |

All four miss the 5 µs p95 goal. These measurements include guard checks
and the diagnostic join. The cost evaluator and LRU run during compilation.

## Verify and replay on CPU

The [Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-408-version-1)
contains the raw observations, frozen profile, projected Nsight events,
input hashes and CPU analysis. With a CPU build of pyreloc on `PYTHONPATH`,
the following commands verify the archive, its contents and replay.

- [Manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue408-2026-12-28-v1/manifest.json)
- Archive SHA-256 `c5404e6a687d26070e6eddcd1cd2543527a83b3f5559a7412541cc5f301348d8`
- Profile SHA-256 `f3e8bc8e2402f62f10c3af18dbcb9330c9196a84a784db377eca7782133f5bff`

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue408-2026-12-28-v1
archive="$downloads/sym-issue408-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue408-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' 'c5404e6a687d26070e6eddcd1cd2543527a83b3f5559a7412541cc5f301348d8' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue408-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.admission_report "$data" \
  --sha256 f3e8bc8e2402f62f10c3af18dbcb9330c9196a84a784db377eca7782133f5bff \
  --output "$downloads/replay.json"
cmp "$data/evaluation.json" "$downloads/replay.json"
```

## Design and interpretation

The [calibration protocol](CALIBRATION.md) provides the fit cases, seven
processes, paired controls and margins. This study refits for the changed
build. The #407 test cases have already been examined. Use fresh held-out
shapes 3×48×80 and 3×512×960, both scales (127 and 255), both original
cuts (0 and 5), and eight Torch threads. Freeze the profile before collecting
any of them. Include two **in-fit controls** at 3×1088×1920, CPU-first,
where the new profile predicts a gain. Keep them separate from the
held-out scores.

Each process shuffles cases and the 17 conversion arms. The controls are
intact Inductor and 14 forced rows. Full admission allows 5N scratch and
4N pinned bytes. Limited admission allows 4N scratch, disables Triton and
permits no pinned storage. Both automatic arms request warm decisions.
Record wrapper setup plus first use, check live ownership on a second call,
then time nine synchronized completed conversions per arm. Check output
bytes, dtype, strides and pageable ownership and reject any unexpected
fallback or dispatch.

Use the median of process medians for conversion. Report the actual
automatic arm, including the cost of its guards, against the lowest
eligible forced or intact median. Signed loss is automatic minus best in
µs. Relative regret is 100 × (automatic / best − 1). An independently
timed arm can finish faster than the reference median. Path-only regret
compares a Sym row to eligible Sym rows. Keeping FX has no path-only score.
The replay includes the heuristic's forced-row comparison, timing ranges,
cold premiums and an illustrative break-even horizon for positive warm
savings. Seven-process minima and maxima give pointwise 98.4375% intervals
for the population median under independent continuous sampling.

### Completed requests

Use Real-ESRGAN x4plus, the fixed RGB dog image, deterministic cuDNN and
a nondefault stream. Charge the image upload, model, contiguous output,
conversion and synchronization through the fresh pageable result. After
one warm-up, interleave 40 requests per arm per worker. Compare CPU-first
Inductor, compatibility, admission and a separate ordinary Torch graph
that moves the conversion to CUDA and copies the result to CPU. The last
arm uses Inductor directly. Its measurements never enter the fit.

Each request table entry is the median across seven process p95 values
(nearest rank). The archive also reports the worst paired process p95
delta after subtracting max(10 µs, 5% of the incumbent). Under independent
rounds that maximum bounds the median of these process-level differences
from above with 99.22% coverage. It does not bound the true request p95.

For an additional sensitivity check, pool 280 samples per arm. With IID
requests the 258th and 274th order statistics give one-sided 97.5% bounds
on p95 by the binomial distribution. Subtract the incumbent's lower bound
from the candidate's upper bound to get a conservative 95% upper bound on
the increase. Compare against the margin at the incumbent's lower bound.
Within-worker correlation can violate IID. Report both analyses and avoid
a deployment claim from the pooled estimate alone.

### Independent safety controls

Exercise all 65,536 FP16 encodings at both scales. Retain the first output
through the second call. Use synthetic cost tables only to guarantee
positive controls for Triton and a Torch cut. Separately trace one warmed
call per path with Nsight Systems. Measure the incremental cost of the
live guard plus decision-ID update over compatibility diagnostics on
2,000 alternating pairs per selected control after 20 warm-up pairs.
Exclude these synthetic decisions from all quality and request summaries.

## Fresh collection

Use the [Real-ESRGAN assets](../real_workloads/README.md) directory as
`$assets`. Configure the CUDA build, Python path, exporter, Triton and
Nsight Systems as in the [benchmark](README.md). Use the same build for
all measurements and run workers serially.

```sh
data=$(mktemp -d)
python -m bench.issue401.calibrate fit "$data"
sha=$(python -m bench.issue401.analyze fit "$data" --output "$data/profile.json")
python -m bench.issue401.admission_checks "$data"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$data/trace" python -m bench.issue401.admission_checks "$data" --trace
python -m bench.issue401.admission "$data" --assets "$assets" --sha256 "$sha"
python -m bench.issue401.admission_report "$data" --sha256 "$sha" \
    --sqlite "$data/trace.sqlite" --output "$data/evaluation.json"
```
