# Repeated weight submission baseline

[Issue #457](https://github.com/JueonPark/sym/issues/457) establishes the
starting point for [reusable bindings](https://github.com/JueonPark/sym/issues/248).
The two paths have different queue and reporting contracts. Their difference
includes all of those costs. To evaluate a later change, compare each path
against its own baseline on the same machine.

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
