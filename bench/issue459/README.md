# Bound compact placement

[Issue #459](https://github.com/JueonPark/sym/issues/459) measures the
submission path for [B1](../issue448/README.md). Both versions upload the
two original FP32 tensors into one fresh allocation on the caller stream,
block once, then let Inductor run the original padding and stack.

## Measurements and replay

The [versioned Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#download-and-verify)
contains the raw process records, CSV tables, kernel hashes, CUDA timings
and checksums for `evaluation-issue459-detr-2027-01-01-v1`.
[Replay the saved measurements on CPU](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#replay-saved-results)
or follow the commands below for a new GPU run. Keep generated files in the
output directory and publish new measurements through the
[Wiki catalog](https://github.com/JueonPark/sym/wiki/Artifacts).

## Results

**Keep B1 opt-in.** The prepared bridge lowered assembly return p50 by
1.13–9.09% across six paired medians, winning 40 of 42 process comparisons.
Completed assembly p50 improved by 1.87–6.68% (36/42). All 21 pinned
comparisons improved, while the intervals for pageable pairs 0 and 2
include zero. Completion p95 regressed by 0.45% and 2.71% on those two
pageable cases. Intact Inductor still won five of six assembly medians.

**Full detection has no consistent completion improvement.** Its p50
changed by −0.57% to +0.14% and all six intervals include zero. Host return
varied more, including a 1.87% regression on pageable pair 0. The median
of all intact Inductor request samples within each process drifted from
87 ms to over 120 ms across the study. We retained all processes and
compare arms within the same randomized runs.

See the [paired comparisons](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#assembly-return),
[setup costs](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#first-invocation-and-memory),
[CUDA analysis](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#cuda-activity)
and [registration experiment](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-459#registration-experiment).

## Reproduce

The [timed revision](https://github.com/JueonPark/sym/tree/a31aec23068be9d15cc199a0bfbc622a45a2a0e9)
ran in Release mode on an RTX 4070 Ti SUPER and Ryzen 7 7800X3D under WSL2
with Torch 2.14.0+cu126, eight Torch threads and a nondefault stream.
Use the [DETR assets and compiler environment](../issue430/README.md)
and a CUDA build with `RELOC_ENABLE_TORCH_EXT=ON`. Set `COCO` to the
directory containing `val2017` and `annotations`. Run the following from
the PR checkout with an unused output directory.

```sh
out=build/placement-study
python -m bench.issue459.placement collect "$out" --assets "$COCO"
python -m bench.issue459.placement replay "$out" > "$out/timing.json"
python -m bench.issue459.export "$out" "$out/tables"
python -m bench.issue459.activity wrappers "$COCO" --output "$out/wrappers" > "$out/host.json"
for seed in 460 461 462; do
    python -m bench.issue459.registration "$COCO" --seed "$seed" > "$out/reg$seed.json"
done
```

For the separate Nsight run, point `PYTHONPATH` at the corresponding
`RELOC_ENABLE_NVTX=ON` build. Keep the same compiler executables.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/activity" python -m bench.issue459.activity collect "$COCO"
python -m bench.issue459.activity report "$out/activity.sqlite" > "$out/trace.json"
```
