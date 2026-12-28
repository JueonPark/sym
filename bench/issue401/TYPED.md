# Completed typed dispatch on the local RTX 4070 Ti SUPER

[#409](https://github.com/JueonPark/sym/issues/409) adds an
[opt-in policy for typed transfers](../../docs/runtime-dispatch.md#opt-in-to-completed-costs-for-typed-v1).
Both matched controls chose the fastest implementation. The four unseen
shapes had no exact evidence. All kept the CPU reference, missing faster
CUDA implementations in three cases. **Keep this policy opt-in.**

## Results on 2026-12-28

Each cell under an implementation is the median of seven process medians
in µs. Staged and fused upload the same INT8 tensor and FP32 scales.
The CPU reference uploads the transformed FP32 tensor. Automatic times
include the caller's preparation, allocation and blocking execution.

| Shape | Split | CPU | Staged | Fused | Automatic | Total regret | Loss (µs) |
|---|---|---:|---:|---:|---:|---:|---:|
| 128×256 | Matched | 884.15 | 1,341.34 | 787.91 | 779.63 | −1.05% | −8.28 |
| 2048×512 | Matched | 1,499.57 | 1,865.31 | 864.48 | 846.82 | −2.04% | −17.66 |
| 32×256 | Held out | 775.04 | 1,344.68 | 785.08 | 762.24 | −1.65% | −12.80 |
| 256×256 | Held out | 944.81 | 1,439.87 | 787.34 | 948.83 | 20.51% | 161.48 |
| 1024×512 | Held out | 1,294.67 | 1,633.87 | 833.50 | 1,333.18 | 59.95% | 499.68 |
| 4096×512 | Held out | 3,879.39 | 2,578.23 | 1,475.66 | 3,880.67 | 162.98% | 2,405.01 |

Total regret is automatic time divided by the best forced time, minus one.
Negative values reflect independent timings of the same path. Across held-out
cases the median and nearest-rank p95 were **40.23% and 162.98%**, above
the 10% and 20% goals. With four cases p95 is the maximum. Signed losses
were 330.58 and 2,405.01 µs. Using the selected path's forced time gives
37.66% and 162.89% regret. At 4096×512, automatic process medians ranged
from 3,840 to 4,028 µs versus 1,445 to 1,500 µs for fused CUDA.

On the matched shapes, the fit rounds gave paired lower savings of 53.62
and 582.63 µs against thresholds of 41.89 and 71.99 µs. First automatic
calls took 940.97 and 940.88 µs versus 924.78 and 1,630.50 µs for CPU.
Assuming the measured warm savings repeat, break-even is 2 and 1 calls
respectively. These are first calls per shape and arm in an initialized
process. Compilation, profile creation and process startup are excluded.

Across the seven test processes, the maximum paired increase in completed
p95 stayed within the larger of 10 µs and 5% of the CPU p95 for every
shape. Preparation alone reached a 20.39 µs paired p95 increase at
1024×512. This includes all preparation relative to explicit CPU routing.
It does not establish a 5 µs incremental guard bound. Forty samples per arm
and seven processes give limited tail precision. There is no end-to-end
model, intact FX comparison, D2H timing or second machine in this study.

## Protocol

The workload dequantizes a CPU INT8 matrix with a per-column scale of 0.5
and transposes it to a fresh dense CUDA FP32 result. Each of seven fit
processes forced all three eligible IDs on two shapes. Each of seven new
test processes ran those shapes and four held-out shapes with fresh inputs,
adding the automatic arm. Every block randomly permuted its arms. The first
block is separate from 40 warm blocks. The collector checked exact values,
output independence, selected and executed IDs, wire and payload bytes.
CPU replay verifies the decisions and traffic for all 8,610 calls.

The fit interval spans the seven process medians. The minimum paired saving
compares each alternative with CPU within the same fit process. For
independent continuous samples, a seven-sample range covers the population
median with probability 98.44% per comparison. This gives no simultaneous
guarantee across shapes or after choosing the fastest row.

Hardware was a Ryzen 7 7800X3D and GeForce RTX 4070 Ti SUPER under WSL2,
driver 617.42, CUDA 12.6, Torch 2.14.0+cu126 and Python 3.14.7. The run
used eight threads, a nondefault CUDA stream, pageable staging and no
persistent scratch. See [#415](https://github.com/JueonPark/sym/issues/415)
for independent machine calibration.

## Reproduce

The [versioned Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-typed-version-1)
contains the raw rounds, target hashes, plan and CPU summary.
Use the [measured revision](https://github.com/JueonPark/sym/tree/209e1dbee36ec7f664efdcc9bb9a2e0967406c45)
with the built Python modules on `PYTHONPATH`. CPU replay needs no GPU.
The archive hash is pinned below.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-typed-2026-12-28-v1
archive="$downloads/sym-issue409-typed-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue409-typed-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' '47fa978b13695de720611c5ec47da2475a185c6667a11704dff920c4bdfcf6e7' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-typed-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.typed_dispatch replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

To repeat on a GPU, use the matching CUDA build and configure `SYM_OPT`
and `SYM_RELOC_EXPORT`. Run from the repository root.

```sh
fresh=$(mktemp -d)
python -m bench.issue401.typed_dispatch collect "$fresh"
python -m bench.issue401.typed_dispatch replay "$fresh" > "$fresh/summary.json"
```
