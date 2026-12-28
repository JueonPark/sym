# Observing completed D2H decisions

[#407](https://github.com/JueonPark/sym/issues/407) compares the
[opt-in shadow](../../docs/completed-cost-evaluator.md#observe-the-heuristic-in-torch)
with the unchanged heuristic and intact Inductor. Only the heuristic
executes inside Sym. All probes in this study use synthetic inputs in
a separate benchmark.

## Design

Keep the [#406 protocol](CALIBRATION.md), including both original cuts,
scales, budgets, and seven independent workers per split. Refresh the fit
on the measured build because the target fingerprint includes the Torch
frontend and exporter. Freeze its digest before running a positive control
on the fit shape 3×32×32, then open the reserved split. No validation or
test samples enter the profile. The control is excluded from every
held-out summary.

In each test process shuffle the 15 reference arms and four additional
arms together. Pair compatibility and shadow under each budget on the same
resident input. Check outputs and ownership before timing nine warm calls.
Record first use separately. The proposal always describes warm execution.
Compare rewritten FX code after replacing only the process-local handle.
Join each prediction to observed calls by decision ID, then replay it
against the profile and native catalog on CPU. Collect independent Nsight
ranges for one synchronized warm call per mode and compare kernel names
in order and the only D2H copy.

For each case take the median across the seven process medians. Use the
best eligible forced row for path-only regret and include intact FX for
total regret. Compute relative regret as 100 × (chosen / best − 1) and
absolute loss as chosen − best in µs. Score a proposed `keep_fx` with the
intact arm. Score the heuristic with its corresponding forced row. Also
report independently timed compatibility and shadow arms, whose signed
differences can be negative due to timing noise. The archive includes
per-arm [min, max] across processes, a pointwise 98.4375% interval for
the median under the protocol's assumptions. The nearest-rank p95 of
eight cases is the maximum. It does not estimate a request-latency tail.

## Local results on 2026-12-28

On the RTX 4070 Ti SUPER and Ryzen 7 7800X3D, all 112 held-out decisions
(8 cases × 2 policies × 7 processes) joined to 1,232 completed calls.
Each mode used 11 calls per arm including the ownership check. All rewrites,
outputs, observed dispatches and transfer sizes matched. All 17 trace pairs
had identical kernel sequences. Full (5N scratch, 4N pinned) used one Triton
kernel at cut 5. Limited (4N scratch, zero pinned, Triton disabled) used four
Torch kernels at cut 4. Both used pageable memory. With a 96 MiB scratch
budget at 3×2160×3840, Triton disabled and no profile, the proposal was
`keep_fx` with `baseline_cost_unknown`. Both executions used cut 4 and a
single **99,532,800-byte** D2H copy each.

Both control predictions matched their baseline evidence and reported
`insufficient_gain`. Held-out coverage was **0/8** under each policy.
All 16 case-policy pairs abstained with `baseline_cost_unknown`. The
following cells give median / p95 across the eight cases per policy.

| Scored choice | Total regret (%) | Total loss (µs) | Path-only regret (%) | Path-only loss (µs) |
|---|---:|---:|---:|---:|
| Full, proposed intact FX | 0 / 88.61 | 0 / 798.64 | — | — |
| Full, forced heuristic row | 26.61 / 226.16 | 108.79 / 402.69 | 8.31 / 126.97 | 22.59 / 324.88 |
| Full, compatibility | 33.24 / 226.32 | 118.49 / 402.97 | 8.63 / 127.08 | 45.22 / 325.16 |
| Full, shadow execution | 23.70 / 223.84 | 99.11 / 398.57 | 6.80 / 125.36 | 32.42 / 320.75 |
| Limited, proposed intact FX | 0 / 0 | 0 / 0 | — | — |
| Limited, forced heuristic row | 168.87 / 282.81 | 1445.33 / 4608.07 | 35.21 / 117.97 | 291.56 / 1651.80 |
| Limited, compatibility | 147.85 / 271.94 | 1445.05 / 4573.46 | 31.46 / 122.63 | 260.84 / 1474.88 |
| Limited, shadow execution | 134.67 / 294.54 | 1214.65 / 4968.73 | 39.24 / 109.52 | 233.22 / 1866.41 |

The proposed full-budget policy met the 10% median gate and **failed the
20% p95 gate**. For the two large CPU-first cases, keeping FX lost 775.39
and 798.64 µs to pageable Triton. At scale 127 the process intervals
overlap (FX 1,611–2,765 µs, Triton 802–2,163 µs). At scale 255 they
overlap too (FX 1,840–2,825 µs, Triton 815–2,368 µs). The limited budget
excludes Triton and intact FX had the lowest median in every case.
Abstention on all cases gives no evidence of predictive coverage.

### Incremental work

Lookup and scoring run once at compile time. No new runtime guard is
installed. On the warm path the diagnostic update joins an ID under the
existing lock. Alternating 2,000 pairs of single updates gave a median
increment of 0.146 µs and p95 of 0.199 µs. Over 200 pairs of 100-call
batches, the corresponding per-call values were 0.144 and 0.240 µs.
Both exclude 20 warm-up pairs. This isolates the join for comparison
with the 5 µs budget.

The actual paired conversion times include other sources of variation.
Subtract compatibility from shadow within each process, take the median
per case, then report median / p95 across cases.

| Budget | Warm difference (µs) | Setup plus first-use difference (ms) |
|---|---:|---:|
| Full | 1.42 / 6.56 | 5.35 / 8.84 |
| Limited | 3.04 / 367.63 | 5.80 / 6.72 |

The wide tails rule out inferring an end-to-end bound from the isolated
join. This conversion study leaves the 95% upper bound on completed-request
p95 regression untested. [#415](https://github.com/JueonPark/sym/issues/415)
tracks independent second-machine calibration. Defaults stay unchanged.

## Verify and replay the saved data

The [Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-407-version-1)
includes the 14 rounds, matched control, frozen profile, timings and a
projection of the Nsight SQLite events. Use a CPU build of pyreloc on
`PYTHONPATH`. Replay rechecks the decision IDs, paired measurements,
native proposals and trace events. No GPU or Torch is needed.

- [Manifest](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue407-2026-12-28-v1/manifest.json)
- Archive SHA-256 `6db5441c3df1c395631a36d155446278b38629226bd5f9a2f4108ba5b515cabf`
- Profile SHA-256 `8e91d5dc54582036f3962c6ddcd2df89612f4ed05ce253fb9fb696afdc0fbc9c`

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue407-2026-12-28-v1
archive="$downloads/sym-issue407-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue407-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' '6db5441c3df1c395631a36d155446278b38629226bd5f9a2f4108ba5b515cabf' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue407-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.shadow_report "$data" \
  --sha256 8e91d5dc54582036f3962c6ddcd2df89612f4ed05ce253fb9fb696afdc0fbc9c \
  --output "$downloads/replay.json"
cmp "$data/evaluation.json" "$downloads/replay.json"
```

## Reproduce on a local GPU

Use a fixed build with Torch, Inductor, Triton, Nsight Systems and the
[calibration environment](CALIBRATION.md#collect-and-replay). Keep runs
serial. Use a new directory for every attempt.

```sh
data=$(mktemp -d)
python -m bench.issue401.calibrate fit "$data"
sha=$(python -m bench.issue401.analyze fit "$data" --output "$data/profile.json")
python -m bench.issue401.shadow control "$data" --sha256 "$sha"
python -m bench.issue401.shadow test "$data" --sha256 "$sha"
python -m bench.issue401.shadow overhead "$data" --sha256 "$sha"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$data/trace" python -m bench.issue401.shadow trace "$data" --sha256 "$sha"
python -m bench.issue401.shadow_report "$data" --sha256 "$sha" \
    --sqlite "$data/trace.sqlite" --output "$data/evaluation.json"
```
