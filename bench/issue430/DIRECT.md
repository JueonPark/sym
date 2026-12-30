# Direct H2D into the final DETR batch

[PR 2 of the #430 plan](https://github.com/JueonPark/sym/issues/430#issuecomment-8204183503)
tests C1, a full GPU zero fill followed by one pitched host-to-device
copy per image channel. **Keep intact Inductor (A) as the reference.**
C1 eliminates the padded upload and improves on both staged Sym paths,
but it took longer than both intact compilations in all 21 assembly and
21 detection comparisons. The 2% assembly target remains open.
The [backend option](../../docs/torch-support.md#direct-h2d-for-a-padded-image-pair)
is explicit. Default placement stays unchanged.

## Paired results on 2026-12-30

All six paths ran in the same randomized blocks on the original
[three COCO pairs](../issue401/DETR.md). Each cell gives **p50 / p95
in ms**, computed within each process, then summarized by the median
of seven fresh processes. The Pixels endpoint ends at the completed CUDA batch.
Detection adds the same eager detector with an existing CUDA mask.
The archive also includes first calls and the eager control.

| Endpoint | Pair | A | Repeat A | Separate | Combined | C1 |
|---|---:|---:|---:|---:|---:|---:|
| Pixels | 0 | 1.143 / 1.592 | 1.166 / 1.553 | 4.243 / 5.739 | 4.055 / 5.324 | 1.415 / 1.889 |
| Pixels | 1 | 1.265 / 1.791 | 1.271 / 1.757 | 4.426 / 5.781 | 4.029 / 5.412 | 2.405 / 3.063 |
| Pixels | 2 | 1.243 / 1.719 | 1.243 / 1.748 | 4.615 / 6.076 | 4.142 / 5.524 | 2.062 / 2.703 |
| Detection | 0 | 92.330 / 93.387 | 92.319 / 93.227 | 96.179 / 97.568 | 96.051 / 97.050 | 92.780 / 93.813 |
| Detection | 1 | 92.749 / 93.646 | 92.590 / 93.754 | 96.544 / 97.822 | 96.425 / 97.683 | 93.921 / 95.081 |
| Detection | 2 | 92.707 / 93.698 | 92.497 / 93.612 | 96.273 / 97.788 | 96.129 / 97.492 | 93.539 / 94.544 |

Compared with the combined path, the median paired reduction in assembly
time was 65.22%, 42.25% and 53.11% for pairs 0, 1 and 2 respectively.

The [paired A/A protocol](README.md) compares process medians before
aggregation. Positive values favor C1 in the first three result columns.
The last column compares repeat A to A. The percentile interval uses
10,000 bootstrap resamples of seven paired differences. The three image
pairs share each process.

| Endpoint | Pair | C1 vs A | 95% interval vs A | C1 vs repeat A | A/A |
|---|---:|---:|---:|---:|---:|
| Pixels | 0 | -19.32% | -26.55% to -17.90% | -22.70% | -0.47% |
| Pixels | 1 | -88.36% | -88.85% to -68.13% | -85.07% | -0.51% |
| Pixels | 2 | -64.80% | -66.85% to -61.30% | -64.70% | +0.16% |
| Detection | 0 | -0.39% | -0.63% to -0.12% | -0.40% | +0.05% |
| Detection | 1 | -1.28% | -1.48% to -1.24% | -1.21% | -0.06% |
| Detection | 2 | -0.91% | -1.09% to -0.77% | -1.22% | +0.25% |

## Where the time went

A separate Nsight Systems collection used three warm samples for each
path and pair. Active time measures the union of H2D intervals. Span
also counts gaps between copies. The table shows medians in milliseconds.
The GPU zero fill precedes the first copy and is outside both H2D metrics.
The profiler introduces overhead, so these times describe the traced
runs only.

| Pair | Path | H2D bytes | Copies | Active ms | Span ms | Zero fill ms | Kernels |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | A | 13,484,628 | 2 | 1.046 | 1.185 | — | 1 |
| 0 | C1 | 13,484,628 | 6 | 1.017 | 1.463 | 0.041 | 0 |
| 1 | A | 15,020,244 | 2 | 0.878 | 0.972 | — | 1 |
| 1 | C1 | 15,020,244 | 6 | 1.375 | 1.925 | 0.032 | 0 |
| 2 | A | 15,196,200 | 2 | 0.978 | 1.094 | — | 1 |
| 2 | C1 | 15,196,200 | 6 | 1.312 | 1.905 | 0.054 | 0 |

All nine C1 ranges show a 42,645,336-byte zero fill followed by six
`cudaMemcpy2DAsync` calls on the same stream, one per RGB plane. There
were no extra transfers or compute kernels. C1 synchronized the stream
once, A twice, and the two staged controls each synchronized nine events.
The two device synchronizations around every range belong to the harness.

- **Pair 0** had similar active H2D times. The number of copies tripled.
  The median total gap between copies rose from 0.139 to 0.470 ms,
  calculated as span minus active time within each range.
- **Pairs 1 and 2** had longer gaps and slower transfers. Active H2D
  increased by 0.497 and 0.334 ms. The three portrait planes had a
  destination pitch of 5,332 bytes, with 2,388 and 2,392 valid bytes per
  row respectively. Pair 0 had 2,048 valid bytes. This sample does not
  isolate the effect of alignment.
- **Initialization** took 0.032–0.054 ms. Removing the entire fill alone
  looks unlikely to close the observed gaps. In [#443](https://github.com/JueonPark/sym/issues/443)
  measure padding-only fill separately from reducing submissions with
  shape-specific copies. Keep C1 as a control.

## Correctness and storage

The six input hashes and original graphs matched #441. All 5,040 timed
calls used a nondefault stream and synchronized endpoints. Pixel bits,
shape, strides, dtype, device and the CUDA mask matched. Logits and boxes
matched the same eager detector at absolute and relative tolerances of
1e-4. Including setup and warm-up, C1 executed 1,008 native stack calls.
All three Sym arms recorded zero fallbacks.

C1 allocates only the fresh final CUDA batch. It used zero Sym staging
and no compact intermediate device buffer. The staged arms each peaked
at 21 MiB of host staging under a 32 MiB limit. CUDA may internally stage
pageable transfers. The median incremental Torch CUDA peak on pair 0 was
42,645,504 bytes for C1 and combined, 56,130,560 for A and 85,291,008
for separate. Median peaks with the detector were 1,221,332,480 bytes for
all six arms. The assembly memory saving did not lower the request peak.

## Reproduce

Use the [Wiki archive and CPU replay commands](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-442-detr-version-1).
The archive contains seven raw runs, 54 extracted ranges, both summaries,
the protocol and checksums. SHA-256 is
`a49b5ccd3a4877c7c4a396c8087107fc970b0014dffd5567f8c2730494db0fe2`. The manifest pins the timing and analysis revisions.

For a new run use the [PR 1 environment and assets](README.md#reproduce).
This local run used pageable inputs, eight threads, one RTX 4070 Ti SUPER
and a Ryzen 7 7800X3D under WSL2. Pinned inputs are covered by correctness
tests. The larger shape search and pinned performance comparison belong
to [#444](https://github.com/JueonPark/sym/issues/444).

```sh
out=$(mktemp -d)
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
python -m bench.issue430.direct collect "$out" --assets "$COCO"
python -m bench.issue430.direct replay "$out" > "$out/summary.json"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
  -o "$out/assembly" python -m bench.issue430.activity --direct collect "$COCO"
python -m bench.issue430.activity --direct extract "$out/assembly.sqlite" > "$out/ranges.json"
python -m bench.issue430.activity --direct report "$out/ranges.json" > "$out/activity.json"
```
