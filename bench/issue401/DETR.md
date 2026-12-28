# DETR padded stack and completed detection requests

[Issue #409](https://github.com/JueonPark/sym/issues/409) evaluates the
[#338 padded stack](https://github.com/JueonPark/sym/issues/338) using
the same inputs across three compiled assembly paths.
**Keep the original Inductor assembly in this study.** It was faster
than either Sym alternative for all three image pairs, both in isolation
and with detection. Benchmark selection leaves production behavior unchanged.

## Local results on 2026-12-29

Times in ms are medians of seven process medians. Pixels ends with a
padded batch on CUDA. Detection includes the same eager DETR model consuming
the batch. Separate leaves the stack in Inductor. Combined places the
two padded images directly into the final batch. The benchmark selects a
graph once before compilation and times that graph independently.

| Pair | Endpoint | Eager | Intact Inductor | Separate | Combined | Selected | Warm regret |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Pixels | 1.244 | 1.137 | 4.660 | 4.285 | 1.128 | -0.78% |
| 0 | Detection | 92.443 | 92.435 | 96.595 | 96.216 | 92.335 | -0.11% |
| 1 | Pixels | 1.393 | 1.299 | 4.814 | 4.502 | 1.269 | -2.29% |
| 1 | Detection | 92.648 | 92.473 | 96.510 | 96.386 | 92.715 | 0.26% |
| 2 | Pixels | 1.359 | 1.234 | 4.737 | 4.289 | 1.246 | 1.02% |
| 2 | Detection | 92.732 | 92.791 | 96.579 | 96.494 | 92.749 | -0.05% |

On pair 0, combined assembly reduced peak incremental Torch CUDA bytes
from 85,291,008 for separate transfers to 42,645,504. Intact assembly
used 56,779,776. With detection all three reached 1,221,687,808 bytes.
The smaller assembly peak did not reduce the request peak. The combined
transfer still sent 29,160,708 more bytes than the original images.

Both pair 0 controls lacked sufficient gain. The two unseen pairs at both
endpoints lacked baseline evidence. The evaluator kept FX in all cases.
The table below uses `100 × (time / fastest compiled time − 1)`.
Eager is a diagnostic control. Negative values reflect independent
measurements of the same path.

| Four unseen cases | Median | Nearest-rank p95 |
|---|---:|---:|
| Forced time of the selected path, regret | 0% | 0% |
| Warm regret | 0.11% | 1.02% |
| Warm regret charging selection over 20 calls | 0.13% | 1.57% |
| Signed loss | −8.57 µs | 242.53 µs |

The one-time selection medians ranged from 124 to 130 µs. The replay also
reports first calls separately. With four cases p95 is the maximum. Both
unseen pixel cases exceeded the p95 margin against intact FX in at least
one process. Both unseen detection cases stayed within the margin of
max(10 µs, 5% of baseline p95). This sample cannot certify a production
tail bound. No default change is supported.

## Execution and resource checks

The [#338 workload](../issue333/padded_stack.py) sorts COCO val2017
images by aspect ratio and pairs opposite extremes. Use the first three
pairs, each with a portrait and a landscape image. The original FX graph
uploads both images and pads them on the GPU. The two Sym implementations
send the full padded contents. One leaves the final stack to Inductor.
The other writes both members into the final batch. These implementations
have different IDs even though their payload sizes agree.

| Pair | COCO image IDs | Unpadded spatial shapes | Original input bytes | Padded bytes sent by Sym |
|---|---|---|---:|---:|
| 0 | 42102, 298251 | 1333×512 and 331×1333 | 13,484,628 | 42,645,336 |
| 1 | 452515, 205333 | 1333×597 and 342×1333 | 15,020,244 | 42,645,336 |
| 2 | 342971, 449661 | 1333×598 and 352×1333 | 15,196,200 | 42,645,336 |

Original traffic is derived from input dimensions. The collector checks
Sym wire bytes through native staging diagnostics. It verifies the one
or two rewritten regions, native executions, and pageable staging of
both members on every call. Torch peak allocation reports exclude
native scratch. Pixel values and strides must match exactly. The mask
must stay intact and logits and boxes must agree with the original
detector within absolute and relative tolerances of 0.0001.

## Protocol and limits

For each case and process, compile assembly with static shapes and
fullgraph. Time first execution separately, take three warm-ups, then
measure 20 randomized blocks. Compiler caches can persist. Synchronize
before timing and after the entire endpoint. The detector is eager in
every detection arm. Its pixel mask is already on CUDA. Image decoding,
preprocessing and output checks are outside timing.

Seven fit processes measure pair 0. Each compiled path and endpoint gets
an interval spanning the seven process medians. Seven new test processes
add held-out pairs 1 and 2 and an independently compiled benchmark choice.
The shared C++ evaluator compares all three compiled graphs before FX
mutation. Its decision is scoped to the image pair, graph endpoint,
inputs, build and target. Keeping the intact graph on unknown evidence
can prevent a regression but cannot establish predictive coverage.

The local system used a Ryzen 7 7800X3D and RTX 4070 Ti SUPER under WSL2,
driver 617.42, CUDA 12.6, Torch 2.14.0+cu126, Python 3.14.7, eight threads,
a nondefault caller stream and inference mode. The experiment measures
completed latency for sequential requests. It does not evaluate asynchronous
overlap, full detector compilation, COCO accuracy or throughput.

Across the 6,384 calls including first calls and warm-ups, 5,320 were
timed warm calls. The separate control executed 2,688 native regions
and the combined control executed 1,344. Together the staging diagnostics
accounted for 114,630,663,168 bytes with zero fallbacks.

## Reproduce

Use the [measured code](https://github.com/JueonPark/sym/tree/2e6cb8db50e1bb8a21043e270d26eb91939b510d)
and put CPU pyreloc and reloc_torch on `PYTHONPATH`. The
[Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-detr-version-1)
contains the raw samples, input hashes, execution settings, graph code
and reference summary. CPU replay requires no detector or images.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-detr-2026-12-29-v1
archive="$downloads/sym-issue409-detr-2026-12-29-v1.tar.gz"
curl -fsSL "$base/sym-issue409-detr-2026-12-29-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' 'acbb91691520016cfed84f79c4192deea3f719208a50c6bfb350e25a54c324a5' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-detr-2026-12-29-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.detr replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

For a new run use a CUDA build, `SYM_OPT`, `SYM_RELOC_EXPORT` and the
[COCO inputs](../real_workloads/README.md#detr-r50-on-coco).
Set `COCO` to the parent of `val2017` and `annotations`. Use
Transformers 4.57.6 and Torchvision 0.29.1+cu126 with the local
`facebook/detr-resnet-50` cache at revision
`1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b`. The loader checks for
missing and mismatched weights and permits unused batch tracking counters.

```sh
fresh=$(mktemp -d)
HF_HUB_OFFLINE=1 python -m bench.issue401.detr collect "$fresh" --assets "$COCO"
python -m bench.issue401.detr replay "$fresh" > "$fresh/summary.json"
```
