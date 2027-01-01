# Blocking compact uploads with Triton layout

[Issue #452](https://github.com/JueonPark/sym/issues/452) compares the layout
stage after the same two blocking H2D copies. The [Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-452)
holds measurements, signed latency changes, confidence intervals, CUDA activity,
memory accounting and CPU replay. These three COCO pairs are development data.
[#454](https://github.com/JueonPark/sym/issues/454) owns held-out confirmation.

## Result

Keep the current defaults. B2 reduced first-call assembly time by
48.48–53.22% against B1, including compilation with available disk
caches. Warm completed assembly p50 rose 3.79–6.15% against A. All six
paired intervals excluded zero. Against B1 it changed by −0.48% to
+2.38%, with a higher median in five conditions. The Triton kernel ran
faster on two pairs in the separate trace, but the time to the first
copy API also increased. Full detection p50 changed by −0.06% to +0.19%
against A. The six development cases show no consistent detector gain.

## What changes

A and its independent repeat compile the intact function. Keep delegates it
through Sym. B1 keeps both pads and the stack in FX after one compact upload
op. B2 uses the same native upload bridge inside one stack op. A Triton program
handles a block of 1,024 consecutive positions in one output plane. It selects
the compact image and channel, reads valid pixels as 32-bit integers and
stores all output bits, including positive zero outside the image.

All compiled arms use the same caller stream and run one layout kernel.
A waits once per image. B1 and B2 wait once after both copies. Neither
uses host staging, reuses the compact buffer across invocations or overlaps
the copies with layout. The [selector](../../docs/torch-support.md#compact-uploads-with-triton-layout)
remains explicit.

## Reproduce

Use the [B1 setup](README.md#reproduce) with the CUDA Torch extension and
Triton. Set `COCO` to the directory containing `val2017` and `annotations`.
Keep the checkout fixed and use a fresh output directory.

```sh
out=build/fused-study
python -m bench.issue448.fused collect "$out/measurements" --assets "$COCO"
python -m bench.issue448.fused replay "$out/measurements" > "$out/results.json"
python -m bench.issue448.activity wrappers "$COCO" --fused --output "$out/wrappers"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/activity" python -m bench.issue448.activity collect "$COCO" --fused
python -m bench.issue448.activity report "$out/activity.sqlite" --fused > "$out/trace.json"
```

Each of seven fresh processes randomizes cases and arm order, including
eager, in 20 paired blocks after setup and three warm-ups. Pinning precedes
measurement. Submission ends at host return. Completion includes device
synchronization. The detector uses the same eager model and resident mask.
Every call checks pixel bits, strides and device. Detection also checks
the mask, logits and boxes with absolute and relative tolerances of 1e-4.

Replay reports positive gains for lower latency. The Wiki CSV files express
the same comparisons as signed latency changes, where negative is faster.
Pair the process p50s or nearest-rank p95s before computing the median
percentage and a 10,000-resample paired bootstrap interval.
