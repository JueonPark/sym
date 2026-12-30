# DETR padding and H2D copy geometry

[PR 3 of the #430 plan](https://github.com/JueonPark/sym/issues/430#issuecomment-8204183503)
compares two independent changes to [C1](DIRECT.md). All four direct
paths are opt-in [backend options](../../docs/torch-support.md#direct-h2d-for-a-padded-image-pair).
The default stays staged.

| Variant | Zero fill | Copy geometry |
|---|---|---|
| C1 | Whole output | One 2D call per channel |
| C2 | Padding only | One 2D call per channel |
| C3 | Whole output | One call per image |
| C2 + C3 | Padding only | One call per image |

**Keep intact Inductor (A) on these three COCO pairs.** C3 reduced
assembly time by 12.13–14.67% relative to C1 and won all 21 paired
comparisons against it. C2 alone reduced bytes written but took
0.18–1.03% longer than C1 by paired median. Adding C2 to C3 changed
the paired median by +0.92%, −1.03% and −1.31% on pairs 0, 1 and 2.

All four direct paths lost every assembly comparison to both intact
controls. Even the best paired medians per input were 5.06%, 67.25%
and 33.27% slower than A. No path met the 2% or 3% gain target.
Detection had just one win over A across the direct paths, by 0.19%
for C3 on pair 0. The wider search in [#444](https://github.com/JueonPark/sym/issues/444)
should test pinning and a broader range of image shapes before
drawing conclusions about other inputs.

## Layout

Each image occupies the top-left rectangle in its own dense CHW slot.
For a source of size `h × w` and a slot of size `H × W`, C2 clears
`[0, h) × [w, W)` and `[h, H) × [0, W)` in every channel. Together with
the valid rectangle these strips partition the slot. Only the bottom
strip covers the corner. Empty strips produce no work.

C3 copies a full slot contiguously. When heights match, consecutive
channels can share one 2D copy with a row per image row. When widths
match, a 2D copy can instead use one row per channel with a destination
pitch of one slot plane. If the plane pitch exceeds the signed 32-bit
pitch range, or both row and plane strides are needed, the binder uses
3D addressing with the actual row pitch and plane height. The native
executor checks the device pitch limit before the first write. The
padding-only path uses the same geometry rules for the two fill regions.

## Paired local results on 2026-12-30

Each cell gives **p50 / p95 in ms**. Compute both statistics within each
process, then take their medians over seven fresh processes on the same
RTX 4070 Ti SUPER with pageable inputs. Each process ran both intact
Inductor compilations, separate and combined staged transfers, eager and
the four direct paths in randomized blocks. The Wiki data includes all
nine paths and first-call times. Pixels ends at the completed batch.
Detection includes the same eager model and resident CUDA mask.

| Endpoint | Pair | A | Repeat A | C1 | C2 | C3 | C2 + C3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pixels | 0 | 1.145 / 1.470 | 1.150 / 1.311 | 1.426 / 1.595 | 1.414 / 1.719 | 1.219 / 1.431 | 1.207 / 1.371 |
| Pixels | 1 | 1.257 / 1.394 | 1.265 / 1.421 | 2.341 / 2.611 | 2.416 / 2.801 | 2.088 / 2.340 | 2.071 / 2.543 |
| Pixels | 2 | 1.264 / 1.609 | 1.260 / 1.719 | 2.011 / 2.581 | 2.019 / 2.855 | 1.694 / 2.017 | 1.726 / 2.187 |
| Detection | 0 | 94.309 / 95.491 | 94.581 / 95.522 | 94.945 / 95.655 | 95.012 / 95.822 | 94.738 / 95.895 | 94.751 / 95.667 |
| Detection | 1 | 94.339 / 95.298 | 94.269 / 95.143 | 95.690 / 96.488 | 95.627 / 96.577 | 95.440 / 96.333 | 95.467 / 96.172 |
| Detection | 2 | 94.305 / 95.699 | 94.542 / 95.186 | 95.376 / 96.337 | 95.381 / 96.468 | 95.093 / 96.087 | 95.232 / 96.091 |

The [A/A protocol](README.md) computes gains within each process before
taking the median. Positive values favor the variant. The 95% interval
resamples seven paired differences 10,000 times. Wins count strictly
faster p50s than A in those seven comparisons. The three pairs share
processes. Use these results as a local comparison on known shapes.

| Endpoint | Pair | Variant | vs C1 | vs A | 95% interval vs A | vs repeat A | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| Pixels | 0 | C2 | -0.18% | -22.65% | -28.45% to -18.06% | -25.18% | 0/7 |
| Pixels | 0 | C3 | +14.51% | -6.56% | -7.05% to -4.73% | -4.84% | 0/7 |
| Pixels | 0 | C2 + C3 | +14.23% | -5.06% | -7.45% to -4.43% | -4.54% | 0/7 |
| Pixels | 1 | C2 | -0.43% | -93.02% | -101.42% to -91.61% | -89.95% | 0/7 |
| Pixels | 1 | C3 | +12.13% | -67.25% | -76.12% to -65.56% | -64.81% | 0/7 |
| Pixels | 1 | C2 + C3 | +11.22% | -69.31% | -72.64% to -65.87% | -68.24% | 0/7 |
| Pixels | 2 | C2 | -1.03% | -59.43% | -62.20% to -56.48% | -59.83% | 0/7 |
| Pixels | 2 | C3 | +14.67% | -33.27% | -36.51% to -32.37% | -35.86% | 0/7 |
| Pixels | 2 | C2 + C3 | +13.70% | -36.49% | -39.25% to -33.48% | -36.15% | 0/7 |
| Detection | 0 | C2 | +0.03% | -0.50% | -0.70% to -0.40% | -0.54% | 0/7 |
| Detection | 0 | C3 | +0.38% | -0.18% | -0.27% to -0.09% | -0.24% | 1/7 |
| Detection | 0 | C2 + C3 | +0.30% | -0.20% | -0.44% to -0.12% | -0.26% | 0/7 |
| Detection | 1 | C2 | -0.09% | -1.40% | -1.66% to -1.12% | -1.31% | 0/7 |
| Detection | 1 | C3 | +0.14% | -1.31% | -1.35% to -0.87% | -1.23% | 0/7 |
| Detection | 1 | C2 + C3 | +0.31% | -0.97% | -1.20% to -0.83% | -0.93% | 0/7 |
| Detection | 2 | C2 | +0.06% | -0.86% | -1.00% to -0.74% | -0.91% | 0/7 |
| Detection | 2 | C3 | +0.24% | -0.59% | -0.84% to -0.41% | -0.56% | 0/7 |
| Detection | 2 | C2 + C3 | +0.25% | -0.80% | -1.00% to -0.48% | -0.74% | 0/7 |

## Separate CUDA traces

The table shows medians of three warm NVTX ranges per case. Active time
is the union of H2D intervals. Span runs from the first start to the last
end. Gaps are computed within each range before aggregation. Fill time
sums the initialization intervals before H2D. The profiler has its own
overhead. Use the unprofiled runs above for completed latency.

| Pair | Path | H2D bytes | Copies | Zero bytes | Fill ms | Active ms | Span ms | Gaps ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | A | 13,484,628 | 2 | 0 | 0.000 | 0.881 | 0.997 | 0.116 |
| 0 | C1 | 13,484,628 | 6 | 42,645,336 | 0.032 | 1.006 | 1.515 | 0.484 |
| 0 | C2 | 13,484,628 | 6 | 29,160,708 | 0.022 | 0.908 | 1.208 | 0.300 |
| 0 | C3 | 13,484,628 | 2 | 42,645,336 | 0.032 | 0.860 | 0.919 | 0.043 |
| 0 | C2 + C3 | 13,484,628 | 2 | 29,160,708 | 0.022 | 0.930 | 1.021 | 0.065 |
| 1 | A | 15,020,244 | 2 | 0 | 0.000 | 0.908 | 1.006 | 0.091 |
| 1 | C1 | 15,020,244 | 6 | 42,645,336 | 0.060 | 1.402 | 1.955 | 0.560 |
| 1 | C2 | 15,020,244 | 6 | 27,625,092 | 0.040 | 1.381 | 1.835 | 0.512 |
| 1 | C3 | 15,020,244 | 2 | 42,645,336 | 0.060 | 1.712 | 1.789 | 0.057 |
| 1 | C2 + C3 | 15,020,244 | 2 | 27,625,092 | 0.040 | 1.506 | 1.562 | 0.056 |
| 2 | A | 15,196,200 | 2 | 0 | 0.000 | 0.761 | 0.841 | 0.080 |
| 2 | C1 | 15,196,200 | 6 | 42,645,336 | 0.116 | 1.065 | 1.438 | 0.380 |
| 2 | C2 | 15,196,200 | 6 | 27,449,136 | 0.081 | 1.188 | 1.576 | 0.529 |
| 2 | C3 | 15,196,200 | 2 | 42,645,336 | 0.116 | 1.125 | 1.177 | 0.053 |
| 2 | C2 + C3 | 15,196,200 | 2 | 27,449,136 | 0.081 | 1.220 | 1.245 | 0.083 |

A uploaded two contiguous images and ran one fused pad and stack kernel
(`triton_poi_fused_constant_pad_nd_stack_0`, name ID 326 in the original
SQLite export). The kernel took 0.043, 0.118 and 0.218 ms on the three
pairs. The zero byte column counts only explicit memset operations.
The direct paths launched no compute kernel. Each synchronized the
caller stream once, compared with twice for A. The two additional
device synchronizations around each range come from the harness.

- **C3 removed most of the gaps between uploads.** The three original
  pairs used two 2D copies each. Gaps fell from 0.380–0.560 ms with C1
  to 0.043–0.057 ms. The payload stayed identical to A in every case.
- **Pair 0 spent more time before the first upload.** C3 had a shorter
  H2D span than A. From the start of the measured range to the first
  GPU copy, the medians were 0.548 ms for C3 and 0.311 ms for A.
  The first CUDA memory API started at 0.378 and 0.213 ms respectively.
  This includes host work and profiler overhead. The 0.032 ms device
  fill accounts for only part of the delay.
- **Pairs 1 and 2 spent longer copying the portrait image.** The first
  upload took 1.388 and 0.785 ms with C3, compared with 0.613 and
  0.484 ms with A. C3 wrote 2,388 or 2,392 bytes per row at a pitch
  of 5,332 bytes. Pair 0 wrote 2,048 bytes at the same pitch. These
  measurements do not isolate the effect of row alignment.
- **C2 saved little device time.** Relative to C1 it saved 0.010–0.035 ms
  in the fill itself. It also replaced one contiguous initialization
  with two pitched calls. Wall time includes submission and completion.
  Adding medians of individual CUDA intervals cannot recover that cost.

### Additional layouts

The profiler also ran two crops of pair 0 for a total of 135 ranges
across five shapes, nine paths and three repeats. Both crops were
excluded from the latency study. With two 320 × 512 images, C2 skipped
initialization and C3 used two contiguous uploads. With 224 × 319 and
331 × 511 images, the combined path used a 3D upload and a contiguous
upload. The 3D right strip generated three 172,032-byte GPU events
from one call. The 2D bottom strip added 656,124 bytes.

The eager control cloned each image requiring no padding on these
crops. Replay counts those device-to-device copies separately and
rejects any such copy in the direct paths.

## Correctness and memory

The measured input hashes and captured graphs matched #442. The timing
study ran 7,560 calls across the two endpoints. Checks outside timing
covered exact FP32 pixel bits, shape, strides, dtype, device, unchanged
mask and logits and boxes at absolute and relative tolerances of 1e-4.
Each direct path executed 1,008 native calls including setup and warm-up.

No Sym path fell back. Direct placement used zero Sym host staging
and zero intermediate device storage. The 42,645,336-byte output
is required by all paths. Median incremental Torch CUDA peaks during
assembly were 42,645,504 bytes on each direct path and 56,130,560,
57,666,048 and 57,842,176 bytes on A. For detection the median peak
was 1,221,332,480 bytes on all five paths for every pair. These figures
exclude CUDA driver allocations outside the Torch allocator. The 32 MiB
staging cap applies to the staged controls.

## Reproduce

The [Wiki archive and CPU replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-443-detr-version-1)
include the seven raw runs, extracted CUDA ranges and both reports. The
archive SHA-256 is `7df38706106aa1db5b67ade07f6f3b581842f5ccc4320d1f95866e37366655f5`. The manifest pins the timing and analysis
revisions. For a fresh run use the [same environment and COCO assets](README.md#reproduce).

```sh
out=$(mktemp -d)
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
python -m bench.issue430.geometry collect "$out" --assets "$COCO"
python -m bench.issue430.geometry replay "$out" > "$out/summary.json"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
  -o "$out/assembly" python -m bench.issue430.activity --geometry collect "$COCO"
python -m bench.issue430.activity --geometry extract "$out/assembly.sqlite" > "$out/ranges.json"
python -m bench.issue430.activity --geometry report "$out/ranges.json" > "$out/activity.json"
```
