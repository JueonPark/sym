# Blocking D2H calibration protocol v1

This is the predeclared single-machine pilot for
[#406](https://github.com/JueonPark/sym/issues/406). Freeze the following
choices and [case table](protocol.py) before fitting. Publication covers
only the measured system. Require independent calibration on a second
machine before drawing a cross-machine conclusion.

## Cases and sampling

Use 7 fresh Python processes per split, serially. Each process shuffles
cases and arm order with a recorded seed. For each case, keep the same
resident synthetic dense CUDA FP16 input for intact Inductor and all
14 Sym implementations. Generate values uniformly in [0, 1) with a
per-case Torch CUDA generator. Test both original transfer positions and
scales 127 and 255 for every case. Run in inference mode on a nondefault
stream with full graphs and static shapes.

| Split | CHW shapes | Torch threads |
|---|---|---|
| Fit | 3×32×32, 3×256×341, 3×256×342, 3×1088×1920 | 8 |
| Validation, shape | 3×384×640 | 8 |
| Validation, context | 3×256×342 | 4 |
| Untouched test for shadow evaluation | 3×64×64, 3×1024×1920 | 8 and 2 respectively |

The two intermediate fit shapes straddle 1 MiB of FP32 payload. Exclude
the three historical Real-ESRGAN shapes from every split. Collect validation
after freezing the fit profile. Keep test inputs out of both this collector
and any tuning. No interpolation is qualified by this pilot. Every unseen
shape, graph or context must return unknown, including interior points.

## Timing and validity

- Record wrapper setup, the first completed call including lazy compilation,
  and nine interleaved warm calls per arm. Cold cost is setup plus first
  use. Warm cost is the within-process median. Compiler disk caches, the
  CUDA context and allocators may already be warm. No reuse horizon is
  assumed. Preparation of benchmark fixtures and validation are untimed.
- Use a synchronized wall clock through host completion. Record incremental
  CUDA allocator peaks separately from logical scratch and pinned payloads.
  Blocking downloads use one ephemeral host buffer, no parameter upload,
  retained staging or overlap. Pinned UINT8 includes the final host copy.
- Reject the entire round on incorrect bytes, dtype, strides, pinning,
  reused live output, an unexpected Sym row, transfer size, counter or
  fallback. Capture order, source version, plan, graph, environment and
  raw samples. A worker failure invalidates the run until repeated from
  the same fixed design. Never replace an unfavorable timing.
- Across independent process summaries, report the median and [min, max].
  Under independent identically distributed continuous rounds the latter
  covers the population median with probability 1 − 2/2⁷ = 98.4375%.
  The lower bound on paired savings is the minimum within-process
  difference of intact and candidate costs. These are pointwise bounds.
  They do not establish simultaneous coverage or p95 regressions.

## Comparisons fixed before collection

Report warm measured winners over all 14 rows with a constant 5N device
and 4N pinned allowance for N elements. Compare the same policy ratios
across sizes. Show the 4N scratch, zero pinned, Triton-off variant separately.
It admits only pageable Torch cuts 0–4. Compare the heuristic and measured
winner within each set. Separate changes caused by exclusions from changes
in measured ordering. Report changes across fixed stages as well as the
overall winner. A measured winner is descriptive, especially when bounds
overlap.

The shared evaluator requires a gain strictly above both 10 µs and 5%,
including automatic pinning against its matching pageable implementation.
For validation report exact-match coverage, unknowns and abstentions,
absolute loss in µs, and total regret including intact FX. Use
100 × (chosen p50 / best feasible p50 − 1). Report path-only regret for
the heuristic against the best eligible Sym row. Future shadow gates
are median total regret ≤10%, nearest-rank p95 ≤20%, incremental warm
lookup and guard p95 ≤5 µs and a 95% upper bound on completed-request p95
regression within max(10 µs, 5%). This conversion-only run cannot qualify
those deployment gates or change dispatch.

## Collect and replay

Use a CUDA build with the [Torch frontend](../../docs/torch-integration.md),
Triton and the exporter configured. Run from a clean checkout with
`PYTHONPATH` set to the build's Python directory and `SYM_RELOC_EXPORT`
set to its exporter. Keep the source revision and machine fixed for the
whole sequence. The collector only accepts the fit and validation splits.

```sh
data=$(mktemp -d)
python -m bench.issue401.calibrate fit "$data"
sha=$(python -m bench.issue401.analyze fit "$data" --output "$data/profile.json")
printf '%s\n' "$sha"
python -m bench.issue401.calibrate validation "$data"
python -m bench.issue401.analyze evaluate "$data" --profile "$data/profile.json" \
    --sha256 "$sha" --output "$data/evaluation.json"
```

The analysis commands run on a CPU build with `pyreloc`. The second
reconstructs the profile from the fit rounds and verifies the supplied
checksum before reading the validation rounds. It reports both budget
policies, all raw row statistics and the [shared evaluator](../../docs/completed-cost-evaluator.md)
decision. The incumbent is the exact original compiled graph. A deliberate
keep uses its measured median for the offline comparison. This excludes
future shadow or admission overhead.

## Compatibility and invalidation

`reloc_torch.d2h_profile.D2HProfile` extends completed placement with a
separate `sym.completed-placement/d2h-1` format. Save the profile digest
outside the file. Load it with `D2HProfile.load(path, sha256=...)` and
call `lookup(program, graph=..., target=..., execution=..., state=...)`.
The result is a native `CostContext` and a list of `CompletedCost` records
for `pyreloc.select`. Obtain identity from the current graph and environment.
Copying the saved identity to a different system invalidates the comparison.

- The graph identifier hashes the isolated FX program's generated code.
  Match the exact endpoint, original placement, scale, shape, canonical
  strides, implementation revision and staging contract. Wire v5 fixes
  FP16 input and fresh pageable UINT8 output. Reinterpretation as an
  enclosing graph or arbitrary FX region is unsupported.
- The target covers CPU ISA, affinity, thread settings, GPU identity
  (hashed UUID), device capability, PCIe topology, driver, kernel, Python,
  Torch, CUDA, Triton and build hashes. A missing sysfs locality field is
  recorded as null for this pilot. No NUMA transferability is assumed.
- Match backend options, completion, stream, allocation lifetime and load
  context exactly. This pilot has no retained buffer owner or growth
  policy. Mismatched fingerprints and unseen states yield empty evidence.
  Regenerate the profile on implementation, device or execution changes.
  Keep new profile digests distinct even for the same input plan.
- Each vector slot corresponds to one named process round. Preserve the
  order across all rows. The round IDs, raw file hashes, source revision
  and profile checksum identify the evidence. Loading verifies the profile
  digest and row contracts. Offline replay also verifies the raw records.
  Failed validation or absent evidence must never authorize a rewrite.
