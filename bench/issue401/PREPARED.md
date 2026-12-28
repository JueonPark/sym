# Prepared H2D with a shared cost evaluator

[#409](https://github.com/JueonPark/sym/issues/409) adds an
[opt-in prepared row policy](../../docs/automatic-prepared-execution.md#shared-prepared-placement).
**Keep it opt-in.** The current policy misses the 10% median and 20% p95
regret targets. All eight unseen cases lacked exact evidence for the CPU
incumbent. It ran in all eight. The original eager FX graph was fastest
in seven, and the prepared CUDA relocation row won the largest upload
after GPU reuse.

## Results on 2026-12-28

Each input is a dense FP32 matrix with 256 columns. The original function
transposes, makes the result contiguous, casts to FP16 and uploads to CUDA.
Times in µs are medians of seven process medians. The best prepared row
is the fastest of three forced implementations. Total regret is
`100 × (automatic / min(best prepared, intact FX) − 1)`.

| Initial history | Rows | Intact FX | Best prepared | Automatic | Total regret |
|---|---:|---:|---:|---:|---:|
| Reset | 96 | 200.68 | 1023.60 CUDA | 1209.32 | 502.60% |
| Reset | 2048 | 713.15 | 1263.85 CPU | 1369.35 | 92.02% |
| Smaller CPU | 96 | 183.31 | 681.56 CPU | 763.98 | 316.77% |
| Smaller CPU | 2048 | 694.50 | 886.91 CPU | 990.76 | 42.66% |
| Same-size CPU | 96 | 188.54 | 593.68 CPU | 695.19 | 268.72% |
| Same-size CPU | 2048 | 689.49 | 744.39 CPU | 826.25 | 19.83% |
| Same-size GPU | 96 | 188.65 | 539.33 CUDA | 1437.67 | 662.07% |
| Same-size GPU | 2048 | 734.27 | 687.49 CUDA | 1749.35 | 154.45% |

| Held-out comparison | Median | Nearest-rank p95 |
|---|---:|---:|
| Automatic vs best prepared | 14.60% | 166.57% |
| Automatic vs best including intact FX | 211.58% | 662.07% |
| Selected forced row vs best including intact FX | 175.45% | 585.68% |
| Automatic loss vs best including intact FX | 618.44 µs | 1249.02 µs |

With eight cases p95 is the maximum. The worst result followed a same-size
GPU transfer at 96×256. The CUDA row could reuse scratch. Returning to the
CPU row required host staging. Even forcing that CPU row took 1293.57 µs.
Automatic process medians ranged from 1342 to 1476 µs and intact FX from
182 to 196 µs. For each held-out case, the maximum paired process p95
increase exceeded the larger of 5% and 10 µs against both the CPU row and
intact FX. These rounds cannot establish a production tail bound.

### Matched 512×256 controls

| History | Saving lower bound (µs) | Required (µs) | Choice | Automatic (µs) | Intact FX (µs) |
|---|---:|---:|---|---:|---:|
| Reset | 59.89 | 54.40 | CUDA | 1149.58 | 397.44 |
| Smaller CPU | −449.91 | 36.86 | CPU | 923.81 | 394.37 |
| Same-size CPU | −545.06 | 29.89 | CPU | 813.45 | 427.04 |
| Same-size GPU | 737.42 | 65.49 | CUDA | 729.28 | 425.53 |

The evaluator switched to CUDA twice. Neither switch made the complete
call faster than the intact graph. Selection only compares prepared rows
within an already admitted region.

## Protocol and limits

Every arm starts with a resource clear. The reset history runs immediately.
The smaller CPU history first runs a 16×256 transfer, and the two reuse
histories first run the specified row on the full input. Priming is outside
the timed interval. The single scratch slot and owner generation are
shared by CPU and GPU paths. The observed states for each implementation
were checked before accepting a sample.

| History | CPU reference | Staged CUDA | CUDA relocation |
|---|---|---|---|
| Reset | cold | cold | cold |
| Smaller CPU | growth | growth | growth |
| Same-size CPU | warm | growth | growth |
| Same-size GPU | growth | cold | warm |

The three IDs have prefix `typed.v1/h2d/`. The CPU row `cpu_reference`
sends two bytes per element. The GPU rows `cpu_stages_cuda_stages@0` and
`cuda_relocate_f32` both send four bytes per element but need four and
eight device scratch bytes per element respectively.

Seven fresh processes measured each forced row at 512×256. The min,
median and max of those process medians give the interval for that row.
Each history gets a separate profile. Seven new processes timed the
same controls and unseen sizes, adding automatic selection and the
original function compiled with the eager FX backend. Each process ran
40 randomized blocks per case with a fresh input per case. Timing includes
the compiled function, preparation, allocation and synchronization.
Compilation, warm-up, calibration, clearing, priming and correctness
checks are excluded. Size and reuse thresholds were zero for this study.

The collector checked values, device, stride, dtype, live output storage,
fallbacks and dispatches. CPU replay verifies decisions, native counts and
payload across 20,160 timed calls, including 16,800 prepared executions.
The GPU UUID is hashed in the published data. The local system used WSL2,
a Ryzen 7 7800X3D, RTX 4070 Ti SUPER, driver 617.42, CUDA 12.6,
Torch 2.14.0+cu126 and Python 3.14.7. Settings were eight threads, one
nondefault caller stream, pageable staging, two buffers and one transfer
stream. This study covers one typed operation, one context and controlled
priming. It does not qualify layout-only transfers, other machines,
Inductor or end-to-end workloads. It does not isolate guard overhead
on repeated steady-state calls.

## Reproduce

Use the [measured revision](https://github.com/JueonPark/sym/tree/787ab5b0dcf3b84171efa029015f1c7795963454)
with the built pyreloc and reloc_torch modules on `PYTHONPATH`.
The [Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-prepared-version-1)
contains raw calls, target and execution settings, and the reference
summary. Verify the pinned archive and replay on CPU from the source root.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-prepared-2026-12-28-v1
archive="$downloads/sym-issue409-prepared-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue409-prepared-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' '5cf914da6808a359fd7dda72eb4aeb2895d1e230c6c3fad4e57575059d0f74ea' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-prepared-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.prepared replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

To collect new data on a local CUDA build, set `SYM_OPT` and
`SYM_RELOC_EXPORT` and run

```sh
fresh=$(mktemp -d)
python -m bench.issue401.prepared collect "$fresh"
python -m bench.issue401.prepared replay "$fresh" > "$fresh/summary.json"
```
