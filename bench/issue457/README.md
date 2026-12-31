# Repeated weight submission baseline

[Issue #457](https://github.com/JueonPark/sym/issues/457) establishes the
starting point for [reusable bindings](https://github.com/JueonPark/sym/issues/248).
The two paths have different queue and reporting contracts. Their difference
includes all of those costs. To evaluate a later change, compare each path
against its own baseline on the same machine.

## Results

[Source measured](https://github.com/JueonPark/sym/tree/7e68d360566bb175eb22ada9b52acf91dfce312a)
and [raw timings, counters, build hashes and execution settings](baseline.json).
One Ryzen 7 7800X3D and RTX 4070 Ti SUPER under WSL2, driver 617.42,
Python 3.14.7, Torch 2.14.0+cu126, eight Torch threads, Release sm_89.
Replay the tables with `python3 -m bench.issue457.study replay bench/issue457/baseline.json`.

All times are in µs. Each row includes 200 completed samples and a separate
200 submission samples. All outputs passed the bit and stride checks.

| Group | Path | Setup | Bind | First | Submit p50 | Submit p95 | Completed p50 | Completed p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Direct | 3018.1 | 214.4 | 1117.6 | 167.6 | 328.2 | 316.5 | 416.7 |
| Small | Prepared | 2721.5 | 135.6 | 6943.5 | 84.4 | 145.9 | 128.3 | 237.4 |
| Decode | Direct | 3587.2 | 17580.8 | 3991.4 | 363.4 | 810.2 | 1158.7 | 1273.1 |
| Decode | Prepared | 4007.6 | 8420.2 | 10652.2 | 203.3 | 581.9 | 914.0 | 1162.2 |

The existing prepared path had lower warm p50 in all four processes for
both sizes. First use was highly variable. For example, small prepared
first calls ranged from 919 to 18,068 µs. In one process decode completed
p95 rose from 1247 to 1432 µs. These measurements characterize two existing
APIs and include their different completion costs. They cannot isolate a
speedup from the ownership fix or predict model latency.

The two paths had equal measured maxima within each size. Pinned codes
are included in prepared bytes. Native peak and retained scratch were
equal. The Torch peak is the allocator increase over the warmed baseline
during the completed loop, including correctness checks. These scopes
exclude Python metadata and do not measure total process memory.

| Group | Prepared bytes | Pinned codes | Native peak / retained bytes | Torch peak increase in bytes |
| --- | ---: | ---: | ---: | ---: |
| Small | 18,440 | 16,384 | 17,408 | 41,472 |
| Decode | 12,656,664 | 12,582,912 | 14,721,024 | 29,361,664 |

### Repeated work

Binding took one parameter snapshot per member and made four measured
native calls per member on both paths. Each first submission built one
native group and two full views per member. The following counts cover
**ten warm submissions** in each process. All four processes agreed.

| Group | Path | Python requests | Python groups | Full views | Native groups | Rebinds | Crossings | Detailed reports |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Direct | 20 | 10 | 40 | 10 | 0 | 100 | 20 |
| Small | Prepared | 0 | 0 | 0 | 0 | 10 | 90 | 0 |
| Decode | Direct | 60 | 10 | 120 | 10 | 0 | 180 | 20 |
| Decode | Prepared | 0 | 0 | 0 | 0 | 10 | 90 | 0 |

Neither path repeated parameter snapshots. Direct converts the report
both at `wait()` and during `close()` for queue accounting. Prepared
matches [#264](../issue264/GROUPS.md) on construction and rebind counts.
Five of its nine measured crossings per warm submission read the
resource's closed state. The other four rebind, submit, wait and capture
counters. Counts alone cannot establish how much time each call costs.

## Controls

Use the [#264 weight shapes](../issue264/groups.py), seed 264 and the same
INT8 codes, per-output FP32 scales and FP16 results for both paths. Small
uses two 64 × 128 matrices. Decode uses four 1024 × 1024 matrices, one
1024 × 4096 and one 4096 × 1024. Each owner packs and pins the codes once.
Both paths use one gather thread, one active group at a time, a 64 MiB native
scratch limit, fresh outputs and no prefetch. Check FP16 bits and strides
against a Torch reference after timing every call.

- Direct runs `PreparedWireWeights.submit(names)`, waits and closes the
  completion, including consumer retirement and normal report accounting.
- Prepared runs `FastWeights.submit(names)` with one `FastTransfers` context,
  implicit prepared groups and native accounting. It waits without requesting
  the optional detailed report.

Each of four fresh processes rotates the four case/path combinations by
one position. Setup includes owner construction and compilation. Bind includes
snapshot preparation and packing. First use pays for lazy queue or group
creation. These are first calls for each owner in an initialized CUDA process.
After five warmups, time 50 completed groups and separately 50 CPU submissions
per combination. Bracket completed latency with device synchronization. End
the submission timer as soon as the handle returns, then complete the same
work outside that timer. Report the median of process medians and the median
of process nearest-rank p95 values. Use the maximum observed bytes over the
four processes for memory.

## Construction diagnostics

After timing, create new owners. [The probe](probe.py) temporarily wraps
the selected Python and pybind entry points during bind, first submission
and ten further submissions. Run it in a single-threaded driver because the
wrappers are process-wide. No probe runs in the latency loops.

- Count successful construction of individual Python transfer requests and
  Python groups separately. Count `BufferView` constructors plus native
  full-view construction deltas from the prepared binder. Rebinding existing
  descriptors counts separately.
- Crossings count Python calls into the libreloc and optional Torch bridge
  APIs listed in `native_calls`, including property reads, submission,
  completion and report conversion. Each call counts once. Torch internals,
  CUDA APIs, compiler processes and out-of-band stats reads are excluded.
- Check group constructions, rebinds and detailed report conversions against
  the prepared owner's native counters. A missing optional extension fails
  collection to avoid silently measuring a different control.

For [placement](https://github.com/JueonPark/sym/issues/459), wrap graph
registration, first execution and warm calls separately. Count both source
views and the destination, and add the new bridge entry point to the probe
alongside `PlacementLayout.execute`. Keep copy bytes, waits and the layout
kernel fixed. For [live scales](https://github.com/JueonPark/sym/issues/461),
include producer checks and parameter snapshots, record fallback and busy
calls separately, and retire the final pending group inside the diagnostic
span. Keep host submission and device completion timers separate in both
studies.

## Reproduce

From the repository root, use a Release CMake build with CUDA, Python and
`RELOC_ENABLE_TORCH_EXT=ON` for the active Torch interpreter. Select the
build directory and a fresh output path. Use an otherwise idle GPU.

```sh
b=build/401-p1
export PYTHONPATH="$b/python"
export SYM_OPT="$b/sym/tools/sym-opt"
export SYM_RELOC_EXPORT="$b/sym/tools/sym-reloc-export"
python -m bench.issue457.study collect build/weight-baseline.json
python -m bench.issue457.study replay build/weight-baseline.json
```

Replay uses only the Python standard library. It checks process identity,
rotation, common provenance, sample counts and construction counts across runs.
