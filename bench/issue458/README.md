# Checked group bindings

[Issue #458](https://github.com/JueonPark/sym/issues/458) moves static layout
and dispatch checks to registration. See the [binding contract](../../docs/fast-transfers.md#reusable-groups-and-reports),
[host-only tests](../../libreloc/test/runtime/StorageTest.cpp) and
[symbolic A → B → A test](../../libreloc/python/tests/torch_frontend/test_auto_prepared.py#L725-L746).

## Results

Creating another slot for an existing binder took **56% less time for Small
and 53% less for Decode** in the isolated test. All four pairs improved.
Rebinding an existing slot saved less than 0.05 µs at the median. The full
transfer experiment shows **no consistent warm latency improvement**. Both
versions already reuse warm slots. Keep the existing defaults.

**How to read the tables.** Negative latency changes mean improvement.
Positive changes mean degradation. Each Δ is `100 × (After − Before) / Before`
using unrounded aggregates from the matched #457 rerun and #458.
[Download the comparison CSV](comparison.csv) for all 36 timing comparisons,
including the direction of each change.

### Matched transfers

We reran the [#457 study](../issue457/README.md) on
[main after #457](https://github.com/JueonPark/sym/tree/51a7c1bcb808cb5d9f6e4902af9609734878a227)
and [#458](https://github.com/JueonPark/sym/tree/712b99d319e0f499ff3c41d9888c44f54353628a).
The [before](before.json) and [after](after.json) samples include all process
timings and build hashes. Each row has 200 completed and 200 separate CPU
submission samples. Times are in µs, aggregated as the median of four
process percentiles. Setup creates the owners and compiles the plan. Bind
packs the weights. First use includes lazy group registration and submission.

| Group | Path | Row | Setup | Bind | First | Submit p50 | Submit p95 | Completed p50 | Completed p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Prepared | Before | 2765.5 | 174.9 | 7122.4 | 115.9 | 196.0 | 147.8 | 266.4 |
| Small | Prepared | After | 2953.5 | 163.8 | 7407.3 | 97.1 | 161.4 | 122.2 | 189.5 |
| Small | Prepared | **Δ latency** | +6.8% | -6.3% | +4.0% | -16.2% | -17.6% | -17.3% | -28.9% |
| Decode | Prepared | Before | 3861.4 | 8301.8 | 9911.5 | 187.7 | 221.9 | 904.2 | 1061.9 |
| Decode | Prepared | After | 4002.5 | 8502.0 | 11075.7 | 196.8 | 457.1 | 935.1 | 1083.0 |
| Decode | Prepared | **Δ latency** | +3.7% | +2.4% | +11.7% | +4.8% | +106.0% | +3.4% | +2.0% |
| Small | Direct | Before | 3086.9 | 165.6 | 1175.3 | 160.3 | 216.9 | 232.9 | 380.7 |
| Small | Direct | After | 3140.6 | 158.0 | 1021.9 | 159.7 | 213.5 | 268.2 | 348.0 |
| Small | Direct | **Δ latency** | +1.7% | -4.6% | -13.0% | -0.3% | -1.5% | +15.1% | -8.6% |
| Decode | Direct | Before | 3379.4 | 15124.3 | 4012.4 | 442.3 | 707.0 | 1065.2 | 1294.3 |
| Decode | Direct | After | 3896.5 | 14572.8 | 4153.8 | 345.1 | 612.4 | 1077.9 | 1380.8 |
| Decode | Direct | **Δ latency** | +15.3% | -3.6% | +3.5% | -22.0% | -13.4% | +1.2% | +6.7% |

The apparent Small prepared p50 improvement occurred in two of four pairs
for both metrics. Decode prepared completed p50 rose in three pairs. Its
submission p95 increased from 221.9 to 457.1 µs (+106.0%), with paired differences
of −337.6, +267.9, +403.1 and −11.2 µs. Direct also varied substantially.
The original [#457 prepared completed p50](../issue457/README.md#results)
was 128.3 µs for Small and 914.0 µs for Decode. No reliable full-transfer
break-even can be inferred from these samples.

### Repeated work and memory

All diagnostic counts matched the archived #457 data in every process.
The first prepared submission created one binder, one native slot and two
views per member. The table counts ten subsequent submissions per process.
Neither path repeated a parameter snapshot.

| Group | Path | Python requests | Python groups | Full views | Native groups | Rebinds | Crossings | Detailed reports |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Prepared | 0 | 0 | 0 | 0 | 10 | 90 | 0 |
| Decode | Prepared | 0 | 0 | 0 | 0 | 10 | 90 | 0 |
| Small | Direct | 20 | 10 | 40 | 10 | 0 | 100 | 20 |
| Decode | Direct | 60 | 10 | 120 | 10 | 0 | 180 | 20 |

Fresh outputs and per-call completion state remain. The bridge builds a
compact storage vector and the runtime reserves a temporary interval list
on each submission. The legacy executor materializes program and view
copies once per slot. The measured byte maxima below agreed across both
paths and builds. They exclude host metadata and temporary vectors.

| Group | Prepared including pinned | Pinned | Scratch peak and retained | Torch peak increase |
| --- | ---: | ---: | ---: | ---: |
| Small | 18,440 | 16,384 | 17,408 | 41,472 |
| Decode | 12,656,664 | 12,582,912 | 14,721,024 | 29,361,664 |

### Isolated binding costs

To investigate the variable submission times, [slots.py](slots.py) times
the Torch bridge with caller-owned packed copies and preallocated CUDA
outputs. No queue submission, copy or kernel runs inside the timers.
Registration constructs and destroys a binder. First includes a new binder
and slot. Extra creates and destroys another slot while holding the first.
Rebind updates the first slot. Each column is timed independently, including
Python call overhead. Values are median nanoseconds per call from the
[raw batches](slots.json). These timings cannot explain the full Decode tail.

| Group | Row | Registration | First | Extra | Rebind |
| --- | --- | ---: | ---: | ---: | ---: |
| Small | Before | 5976.5 | 12050.5 | 5561.5 | 538.5 |
| Small | After | 5594.5 | 8751.5 | 2447.5 | 495.0 |
| Small | **Δ latency** | -6.4% | -27.4% | -56.0% | -8.1% |
| Decode | Before | 18935 | 37989 | 17601 | 1097.5 |
| Decode | After | 15670 | 23898.5 | 8221 | 1072 |
| Decode | **Δ latency** | -17.2% | -37.1% | -53.3% | -2.3% |

## Reproduce

Use the [#457 controls](../issue457/README.md#controls) on an idle GPU.
The machine was a Ryzen 7 7800X3D with an RTX 4070 Ti SUPER under WSL2,
Torch 2.14.0+cu126 and eight Torch threads. Both Release builds used the
same compiler executables. The generated FP16 weight plan had SHA-256
`f60e4b32209dca2b90a243c033068436d6b657f3c3e89ff64a6b3a35c4d66214`
in both builds. The before runtime and both extension hashes match #457.

From each corresponding checkout, set `PYTHONPATH` to its build's Python
directory and the checkout root. Set `LD_LIBRARY_PATH` to prefer its
`libreloc` directory. Set `SYM_OPT` and `SYM_RELOC_EXPORT` to the common tools.
For rotation indices 0 through 3, run before then after on even indices and
reverse on odd indices. Run the isolated study in a separate pass, using
the same absolute path to this version of `slots.py` in both checkouts.

```sh
python -m bench.issue457.study collect unused --rotation "$i"
python "$probe" "$i"
```

Each command emits one JSON object. Collect the four objects in rotation
order per build. The isolated study reverses the two sizes on odd indices.
Each process warms each operation 50 times and records 21 batches of 200
calls. Take the median batch mean per process, then the median across the
four processes. Replay full transfers without CUDA from the repository root.

```sh
python3 -m bench.issue457.study replay bench/issue458/before.json
python3 -m bench.issue457.study replay bench/issue458/after.json
```
