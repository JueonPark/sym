# Completed placement and intact eager FX

[#409](https://github.com/JueonPark/sym/issues/409) adds an opt-in
[shared placement evaluator](../../docs/completed-placement.md#shared-evaluator-opt-in).
It makes one decision inside an admitted blocking region. We also timed
the original conversion through the eager FX backend to measure the cost
of entering that region. **Keep shared placement opt-in.** Both comparisons
missed the 10% median and 20% p95 regret targets.

## Results on 2026-12-28

All inputs have 256 columns. The layout path transposes a dense FP32
matrix. The cast paths also narrow to FP16. Each time in µs is the median
of seven process medians. Best placement compares the four forced paths.
Total regret compares automatic time with the faster of best placement and
intact FX. It includes any extra automatic selection cost.

| Transfer | Rows | Automatic path | Intact FX | Best placement | Automatic | Total regret |
|---|---:|---|---:|---:|---:|---:|
| H2D layout | 96 | native | 171.2 | 337.8 | 355.1 | 107.48% |
| H2D layout | 2048 | native | 554.6 | 491.1 | 752.2 | 53.18% |
| H2D cast | 96 | torch_cpu | 174.7 | 350.7 | 367.7 | 110.54% |
| H2D cast | 2048 | torch_cpu | 636.7 | 574.7 | 772.5 | 34.42% |
| D2H cast | 96 | torch_cpu | 187.5 | 330.9 | 343.2 | 83.08% |
| D2H cast | 2048 | torch_cpu | 322.3 | 539.4 | 865.8 | 168.66% |

The six held-out shapes had no exact baseline evidence. Each retained
the placement incumbent. Intact eager FX won four cases. Torch GPU replay
won the two larger uploads. For the worst case, the 2048×256 download,
automatic process medians ranged from 839 to 908 µs. Intact FX ranged
from 311 to 329 µs.

| Held-out comparison | Median | Nearest-rank p95 |
|---|---:|---:|
| Automatic vs best placement | 19.77% | 60.51% |
| Automatic vs best including intact FX | 95.28% | 168.66% |
| Forced time of selected path vs best including intact FX | 87.76% | 158.56% |
| Automatic loss vs best including intact FX | 195.43 µs | 543.53 µs |

With six cases p95 is the maximum. For each case we also took the maximum
across processes of the automatic p95 increase minus the larger of 10 µs
and 5% of the baseline p95. All six held-out cases exceeded this margin
against intact FX. Only the larger H2D cast stayed within the margin
against the forced placement incumbent. This small study cannot establish
production tail latency.

### Matched 512×256 controls

| Transfer | Estimated saving lower bound (µs) | Required (µs) | Choice | Automatic (µs) | Intact FX (µs) |
|---|---:|---:|---|---:|---:|
| H2D layout | −83.42 | 20.60 | native | 446.3 | 254.6 |
| H2D cast | 32.91 | 26.10 | torch_gpu | 486.9 | 308.7 |
| D2H cast | −42.69 | 21.80 | torch_cpu | 464.6 | 236.5 |

Only the H2D cast cleared the placement threshold. Its intact FX graph
was still faster. The saved native region and the controlled CPU replay
both run inside the transformed graph. Neither measures the original graph
in its backend.

## Protocol and limits

Seven fresh fit processes measured four forced paths. Each supplied a
warm median for every path at 512×256. The min and max of those medians
form the interval. Seven new processes measured the matched controls and
both held-out sizes, adding automatic placement and intact eager FX.
Each process used fresh synthetic inputs and 40 randomized blocks per case.
Timing starts before the compiled function and ends after synchronization.
Preparation, allocation and execution are included. Warm-up, profile
construction, compilation and correctness checks are outside the interval.

The collector checked output values, strides, live storage independence,
observed placement and fallback counters. The replay reconstructs the
profile from fit data and checks automatic decisions and native typed
dispatch counts and payload bytes across 18,480 measured calls, including
4,480 typed Sym executions. The replay uses the recorded machine identity
with a hashed GPU UUID. New runs recalibrate on their own machine.

Hardware was a Ryzen 7 7800X3D and RTX 4070 Ti SUPER under WSL2 with
driver 617.42, CUDA 12.6, Torch 2.14.0+cu126 and Python 3.14.7.
We used eight threads, a nondefault caller stream, pageable staging,
two buffers and one transfer stream. Two typed contexts per device let
CPU and GPU paths retain their distinct resources. The single-slot
eviction case has a separate regression test. The experiment covers
warm blocking transfers on one machine. It does not qualify cold calls,
Inductor, end-to-end models, other allocation policies or other targets.

## Reproduce

Use the [measured revision](https://github.com/JueonPark/sym/tree/0c882c4bdb33a0f2bf6d55ef9502aef778135448)
with the built pyreloc and reloc_torch modules on `PYTHONPATH`.
The [Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-placement-version-1)
contains all raw calls, target and execution settings and the reference
summary. Verify the pinned archive and replay on CPU from the source root.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-placement-2026-12-28-v1
archive="$downloads/sym-issue409-placement-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue409-placement-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' 'c6b5ce112af93a217acfba711a3c2dc8ebeda096b79542823b4e3928b9cfd446' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-placement-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.placement replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

For a new GPU run use the matching CUDA build, configure `SYM_OPT` and
`SYM_RELOC_EXPORT` and run

```sh
fresh=$(mktemp -d)
python -m bench.issue401.placement collect "$fresh"
python -m bench.issue401.placement replay "$fresh" > "$fresh/summary.json"
```
