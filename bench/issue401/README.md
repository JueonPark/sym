# D2H decisions against intact FX

[#403](https://github.com/JueonPark/sym/issues/403) establishes the regression
benchmark for [#401](https://github.com/JueonPark/sym/issues/401). The current
[provisional heuristic](../../libreloc/python/reloc_torch/d2h.py) still runs.
There are two comparisons. How much time does the chosen implementation lose
to the best eligible Sym path? How much could we save by keeping the original
FX graph in Inductor?

See the [local calibration protocol and results](CALIBRATION.md) for
[#406](https://github.com/JueonPark/sym/issues/406). It uses independent
synthetic inputs and keeps these three historical shapes out of fitting.

The [shadow evaluation](SHADOW.md) uses the reserved test split and checks
the actual dispatches against compatibility mode for [#407](https://github.com/JueonPark/sym/issues/407).

The [admission study](ADMISSION.md) measures retained and replaced graphs,
Real-ESRGAN request latency and the separate transparent Torch experiment for
[#408](https://github.com/JueonPark/sym/issues/408).

The [typed H2D study](TYPED.md) compares equal-wire implementations and
checks CPU fallback on held-out shapes for [#409](https://github.com/JueonPark/sym/issues/409).

The [completed placement study](PLACEMENT.md) compares the four eligible
placement paths with the original eager FX graph for [#409](https://github.com/JueonPark/sym/issues/409).

The [prepared H2D study](PREPARED.md) compares three typed implementations
after scratch reset, growth and reuse for [#409](https://github.com/JueonPark/sym/issues/409).

The [CogVideoX row-scale study](ROW_SCALE.md) measures INT8 weight
restoration and the enclosing projection against intact Inductor for
[#409](https://github.com/JueonPark/sym/issues/409).

The [GraphSAGE lookup and inference study](GRAPHSAGE.md) compares
indexed uploads with intact Inductor for [#409](https://github.com/JueonPark/sym/issues/409).

The [DETR padded stack study](DETR.md) compares separate and combined
transfers for image assembly and detection under [#409](https://github.com/JueonPark/sym/issues/409).

## Download and verify the recorded run

The [#401 Artifacts Wiki](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401)
hosts [`evaluation-issue403-2026-12-27-v1`](https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue403-2026-12-27-v1/manifest.json).
It contains the raw timings, copy records, historical replay, environment
and the Nsight data needed to check all 45 transfers. From the repository
root, download the single archive part and verify it on CPU with Python 3.10+
and the standard library.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue403-2026-12-27-v1
archive="$downloads/sym-issue403-2026-12-27-v1.tar.gz"
curl -fsSL "$base/sym-issue403-2026-12-27-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' '27a7d8e04bea2a25f154c279d833cf19fd9996a5ed92f8c8da9608652440e99f' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue403-2026-12-27-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python3 -m bench.issue401.trace "$data/decisions.json" "$data" --output "$downloads/checked.json"
cmp "$data/copies.json" "$downloads/checked.json"
```

For subsequent #401 work, keep benchmark code, tests, minimal offline
fixtures and result summaries in the source tree. Publish raw samples,
profiles, calibration and evaluation data as [versioned Wiki artifacts](https://github.com/JueonPark/sym/wiki/Artifact-Management).
Link each version and pin its archive checksum alongside the results.

## Replay the historical decisions on CPU

From the repository root, set `PYTHONPATH` to the build's Python directory
and `SYM_RELOC_EXPORT` to its exporter. No CUDA device, Torch or model assets
are needed for this step.

```sh
python -m bench.issue401.replay
python -m pytest libreloc/python/tests/test_d2h_replay.py -q
```

The replay exports a verified wire-v5 plan for each CPU-first input. It checks
the default selection and all 14 candidates against the [#400 data](../../docs/qualification/d2h-bytes/results.json),
then disables Triton and sets the GPU scratch cap by shape. Only pageable
Torch cuts 0–4 qualify. Each time below is the median of the stored conversion
samples for the indicated arm. The constrained automatic call was absent from
that experiment.

| CHW height | Cap | Selected cut 4 | Best eligible cut 0 | Path regret | Intact CPU-first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 720 | 12 MiB | 1.499 ms | 1.377 ms | 8.8% | 0.789 ms |
| 1440 | 48 MiB | 22.925 ms | 10.303 ms | 122.5% | 3.092 ms |
| 2160 | 96 MiB | 52.927 ms | 27.359 ms | 93.5% | 7.074 ms |

Path regret for this replay is `100 × (selected forced p50 / best eligible forced p50 − 1)`.
The intact graph remains a separate baseline. A custom op running cut 0 can
prevent fusion of CPU operations that Inductor could otherwise optimize.

## Measure automatic execution on CUDA

Use a CUDA build with the [Torch frontend](../../docs/torch-integration.md),
Triton, Pillow and the [Real-ESRGAN assets](../real_workloads/README.md).
Set `assets` to the directory containing the checkpoint, BasicSR sources and
`dog.jpg`. Run from the repository root with the same build environment as above.

```sh
out=build/issue401-results
mkdir -p "$out"
python -m bench.issue401.benchmark --assets "$assets" --output "$out/decisions.json"
```

Each size uses the same FP16 RRDBNet output on a nondefault CUDA stream,
eight Torch threads, deterministic cuDNN and inference mode. The conversion
receives a resident contiguous CHW tensor. The original CPU-first graph
downloads FP16 before the pointwise stages. The original GPU-first graph
performs those stages on the GPU and downloads UINT8.

| Arm | Execution |
| --- | --- |
| `inductor_host`, `inductor_device` | Compile each unchanged expression including its blocking `.cpu()`. These are the two original graphs. |
| `split_pack` | Compile only the GPU stages and call eager `.cpu()` afterward. This preserves the older diagnostic control. |
| `auto_host`, `auto_device` | Run the two original expressions through Sym + Inductor with default D2H policy. |
| `limited_host`, `limited_device` | Run both through Sym + Inductor with the shape-specific cap above and Triton disabled. |
| `cut0` through `cut5` | Force the CPU-first graph to each Torch boundary with Triton disabled. Check eligibility under the comparison budget before using a time. |
| `fused`, `pinned_to_pageable` | Force cut 5 with exactly N bytes of GPU scratch for N elements. Only fused Triton fits. The staged variant downloads into N pinned bytes and includes the host copy to fresh pageable storage. |

All arms return the same bytes, shape, dtype, strides and fresh pageable
storage. The benchmark holds the first result across a second call and checks
the second result immediately. It checks each Sym backend's original cut,
selected implementation, scratch and pinned payload, actual dispatch counts,
observed bytes and fallbacks. Scratch caps cover live Sym temporary payloads
per call. Torch's measured peak can include allocator rounding and other work.

### Measurement protocol

- Compile with `fullgraph=True` and `dynamic=False`. Raise Dynamo's recompile
  limit locally so each backend can compile the same Python function. Reset
  Dynamo between sizes.
- Record model first use separately. `cold_ms` includes the first call to each
  conversion, including lazy compilation. Later arms can reuse caches in the
  same process. The ownership check also warms each arm before timed trials.
- Shuffle all arms within each round using seed 401. Default counts are 20
  conversions and eight requests per arm. Synchronize before and after each
  call. Exclude output validation from the timer. Report raw milliseconds,
  median, nearest-rank p95 and peak incremental Torch CUDA allocation above
  the resident baseline. Host allocations are outside that peak.
- A request starts from a resized CPU FP32 image and includes H2D, inference,
  contiguous output materialization, conversion and download. Loading and
  decoding are excluded. Eight request samples make p95 the maximum. Treat
  them as a regression check only.
- Compare each automatic call with the intact graph of the same original
  order. Compare the CPU-first constrained call with eligible forced CPU-first
  paths. The split control and pinned staging cannot enter the zero-pinned
  budget ranking. The default and constrained policies have different feasible
  sets.

### Verify physical copies separately

Capture one warmed conversion per arm. Use a fresh output directory for each
run. The profiler stays outside the timing run.

```sh
for h in 720 1440 2160; do
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$out/trace-$h" python -m bench.issue401.benchmark --assets "$assets" \
    --trace-height "$h" --output "$out/trace-$h.json"
done
python -m bench.issue401.trace "$out/decisions.json" "$out" --output "$out/copies.json"
```

The trace checker matches output hashes and selected rows to the timing run.
It requires exactly one NVTX range and one CUPTI copy per arm. The copy must
be D2H with the expected payload. A staged CPU copy stays local to the host.

## Boundaries for later calibration

Reserve these three shapes and the archived results for regression.
For [#406](https://github.com/JueonPark/sym/issues/406), assign new shapes
and contexts to separate fit, validation and untouched test sets before fitting.
Use independent process rounds on each target. Include sizes around allocator
thresholds and both cold and reused states. Keep the test set sealed until
the policy and margins are fixed. Measure changes of winner at constant
eligibility separately from exclusions due to budget or kernel availability.
These single-process measurements cannot qualify a new default.

## Measured results on an RTX 4070 Ti SUPER

The [timing run](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401) (`decisions.json`) used
Sym runtime and compiler revision [`f6bdbea`](https://github.com/JueonPark/sym/tree/f6bdbea6a89e831068d008133660a1c92cc4128e),
Torch 2.14.0+cu126, Triton 3.8.0 and driver 617.42. The asset and output hashes
match #400 at all three sizes. All 12 Sym arms per size completed 30 calls
each, including two initial calls, with zero fallbacks.

### CPU-first input

Measured conversion p50 in milliseconds. Both automatic columns time actual
calls. The last column compares the constrained automatic call to the fastest
eligible forced Sym path, using the raw medians before rounding.

| Output | Intact FX | Default (Triton 5) | Limited (Torch 4) | Best limited forced (Torch 0) | Limited path regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| 720p | 0.744 | 0.520 | 1.555 | 1.250 | 24.3% |
| 1440p | 3.235 | 1.438 | 21.944 | 10.337 | 112.3% |
| 4K | 6.620 | 2.977 | 51.911 | 26.501 | 95.9% |

Default Sym was faster than intact CPU-first FX at each size. With the
constraints, even the best eligible Sym path took about four times as long
as intact FX at 4K. For that size the full-request medians were 1048.79 ms
for intact FX, 1045.51 ms for default Sym and 1090.70 ms for constrained Sym.
These eight-sample request medians cannot establish an application speedup.

### GPU-first input and staging controls

Measured conversion p50 in milliseconds. The last two columns isolate the
staging difference on the same fused CPU-first path with pageable output.

| Output | Intact GPU-first FX | Default GPU-first | Limited GPU-first | Split pack | Fused pageable | Fused via pinned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 720p | 0.419 | 0.524 | 1.619 | 0.406 | 0.523 | 0.526 |
| 1440p | 1.278 | 1.330 | 22.088 | 1.360 | 1.333 | 1.545 |
| 4K | 2.829 | 3.102 | 51.279 | 3.022 | 3.158 | 3.059 |

The intact GPU-first graph had a lower median than default Sym at every
size. Original placement therefore matters even when both automatic graphs
select the same packer.

Nsight Systems 2025.6.3 recorded one download of the expected size in each
of 45 ranges (see `copies.json` in the [archive](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401)). At 4K,
the limited call downloaded 99,532,800 bytes and peaked at 94.92 MiB of
incremental CUDA allocation during warm conversion. The default call
downloaded 24,883,200 bytes and peaked at 23.73 MiB. Cut 0 downloaded
49,766,400 bytes with no additional CUDA allocation.
