# GraphSAGE indexed lookup and full inference

[Issue #409](https://github.com/JueonPark/sym/issues/409) follows
[the #336 indexed lookup fix](https://github.com/JueonPark/sym/pull/357).
**Keep the original Inductor graph in all eight benchmark cases.**
It beat the Sym rewrite for both isolated lookup and complete inference
on all four batches. The benchmark compares plans before mutation and
leaves production routing unchanged.

## Results on 2026-12-28

Each time in ms is the median of seven process medians. Lookup selects
100 FP32 features per row, narrows to FP16 and uploads. Request includes
the edge upload and inference for 256 seeds. The graph includes three
GraphSAGE layers and FP32 neighborhood reductions. The indexed rewrite
leaves edge transfer and aggregation to Inductor.

| Batch | Rows | Endpoint | Eager | Intact Inductor | Sym + Inductor | Selected graph |
|---|---:|---|---:|---:|---:|---:|
| 0 | 122177 | Lookup | 6.791 | 4.207 | 6.854 | 4.244 |
| 0 | 122177 | Request | 18.755 | 7.723 | 11.209 | 7.724 |
| 1 | 123686 | Lookup | 10.726 | 4.448 | 7.145 | 4.360 |
| 1 | 123686 | Request | 19.141 | 7.931 | 11.524 | 7.896 |
| 15 | 132936 | Lookup | 11.282 | 5.173 | 7.840 | 5.130 |
| 15 | 132936 | Request | 20.784 | 8.626 | 12.714 | 8.712 |
| 18 | 112961 | Lookup | 6.668 | 3.782 | 6.519 | 3.861 |
| 18 | 112961 | Request | 17.169 | 7.288 | 10.545 | 7.227 |

The two matched batch 0 controls kept FX for insufficient gain. Each
of the six unseen batch/endpoint pairs had unknown baseline cost, so
the shared evaluator kept FX. The separately timed selected graph was
independently compiled. Negative loss reflects timing variation between
two executions of the same path.

| Held-out result against the faster compiled graph | Median | Nearest-rank p95 |
|---|---:|---:|
| Forced time of selected path, regret | 0% | 0% |
| Warm regret | −0.64% | 2.11% |
| Warm regret charging selection over 40 calls | −0.59% | 2.19% |
| Signed loss | −39.21 µs | 86.40 µs |

Regret is `100 × (selected time / faster compiled time − 1)`. Eager is
a diagnostic control. At six cases p95 is the maximum. One-time selection
medians ranged from 122 to 136 µs on the unseen cases. Four of the six
exceeded the p95 margin against intact FX in at least one process.
The margin is max(10 µs, 5% of baseline p95). The results show that
abstaining worked for this sample. They cannot establish a production
tail bound or a predictive advantage on new graph shapes.

## Protocol and checks

The original 20-batch ogbn-products trace from #298 supplies the first
batch for calibration, then its successor and the largest and smallest
sampled neighborhoods by row count for held-out comparisons. Each
endpoint and batch gets a separate dynamic fullgraph compilation. Seven
fit processes measured all forced arms. For each compiled arm, the min,
median and max of process medians give the completed-cost interval.
Seven fresh processes also ran the selected graph. Each process times
first execution separately, warms up three times and measures 40 paired
blocks in randomized arm order. Compiler caches may persist. Timings cover
the call through device synchronization on a nondefault caller stream.

The collector checked exact Sym and intact outputs including strides.
Lookup also matched eager. On these four batches, no predictions differed
from eager and no logits were outside the 0.003 absolute and relative
tolerances. This subset does not supersede #357's full-trace accuracy
check. The 10,640 warm calls are part of 11,704 calls including first
calls and warm-ups. There were 3,080 native indexed executions, no
fallbacks and 75,637,038,400 observed feature bytes. The native counter
covers feature traffic only. For example, batch 0 transfers 24,435,400
feature bytes and the request also transfers 2,921,072 edge bytes.
Peak incremental Torch CUDA bytes and first-call times are in the replay.

One RTX 4070 Ti SUPER with Ryzen 7 7800X3D under WSL2, driver 617.42,
CUDA 12.6, Torch 2.14.0+cu126, Python 3.14.7, eight threads. The study
covers inference on a frozen trace with no inter-request overlap.

## Reproduce

Use the [measured revision](https://github.com/JueonPark/sym/tree/ce429c1d58a4bf92eb1e7ea5798c736e47c9555e)
with CPU pyreloc and reloc_torch on `PYTHONPATH`. The [Wiki archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-graphsage-version-1)
contains all timings, graph code, counters, target settings, an input
hash and the summary. CPU replay needs no OGB data.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-graphsage-2026-12-28-v1
archive="$downloads/sym-issue409-graphsage-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue409-graphsage-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' 'd46e711a5818629b9e3420b1109b002799808514dc892e349ecff3e59e1ee375' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-graphsage-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.graphsage replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

For new timings use the matching CUDA build with `SYM_OPT` and
`SYM_RELOC_EXPORT`. Set `TRACE` to the #298 `graphsage-products.pt`
file with SHA-256 `0f60b04d9d78b0138a79c78344541472a4e3ce3dc2db9466c82fb772e87c3719`.
The [preparation guide](../real_workloads/README.md#graphsage-on-ogbn-products)
describes the required data. Resampling can change dimensions and require
a new fixed protocol. The collector checks the four batch descriptors.

```sh
fresh=$(mktemp -d)
python -m bench.issue401.graphsage collect "$fresh" --assets "$TRACE"
python -m bench.issue401.graphsage replay "$fresh" > "$fresh/summary.json"
```
