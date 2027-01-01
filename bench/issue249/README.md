# Qwen3 layerwise KV offload

This experiment connects [#249](https://github.com/JueonPark/sym/issues/249)
with the [#302 prefix study](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).
The [Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-249)
contains the timing samples, signed comparisons, correctness probes,
CUDA activity and offline replay. See the
[request contract](../../docs/fast-transfers.md#layerwise-kv-offload).

## Controls

All four paths start from the same immutable BF16 prefix in pinned memory,
restore all 36 layers on every step, append the same rows and copy only
the new rows back to the host. Each step returns fresh head-major K and V
to unmodified Qwen attention. No layer is retained on device across steps.

| Arm | Transfer schedule | GPU slots |
|---|---|---:|
| Whole | PyTorch, all layers together on the caller stream | 1 × 36 layers |
| Serial | Sym, groups of three on the caller stream | 2 × 3 layers |
| Torch | PyTorch, next group on a copy stream | 2 × 3 layers |
| Prefetch | Sym, next group on a copy stream | 2 × 3 layers |

Compare Prefetch with Serial to isolate scheduling and with Torch to
measure the cost of the checked API. Whole also changes copy granularity
and scratch size. Each arm loads the original prefix and, from the second
step, the prior additions. All arms write back even the final step.
Use the same budget of 3 GiB for KV scratch and 4 GiB of pinned storage.
Returned attention tensors, model weights and workspaces are separate.

The benchmark times a single SQuAD-derived prompt at two prefix lengths.
It consumes 32 suffix tokens and produces four greedy tokens, validating
them against a resident Transformers cache. Prefix creation, tokenization,
model loading and input placement precede timing. First token includes
request setup. Completion includes reading every token, draining the request
and synchronizing the device. Decode is the mean per remaining token.
Inductor compiles the decoder layers with an explicit break at cache update.
The benchmark fails on Dynamo's recompile limit. The eager model runs
in separate processes.

## Reproduce

Use a Release CUDA build with Torch and the project's compiler tools on
the environment paths. Set `QWEN302` to the extracted `qwen-serving`
directory of [version 2](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302).
The driver verifies its input helper by SHA-256. Cache the pinned model in
`HF_HOME` and set `DATA_QWEN` to SQuAD v2's `dev-v2.0.json`. Use an empty
output directory and keep the checkout fixed.

```sh
export PYTHONPATH="$PWD:$PYTHONPATH:$QWEN302" TORCHINDUCTOR_COMPILE_THREADS=3
out=build/kv-study
mkdir -p "$out"
for i in 0 1 2; do
    python -m bench.issue249.qwen "$out/compiled-$i.json" --seed "$i" --compile
    python -m bench.issue249.qwen "$out/eager-$i.json" --seed "$i"
done
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/kv" python -m bench.issue249.qwen "$out/profile.json" \
    --compile --profile --warmups 2 --rounds 1
```

The unprofiled runs use five warm-ups and 30 randomized paired blocks
per process and length. Report the median of the three process p50s or
nearest-rank p95s and the median paired percentage change. Negative
latency changes are faster. The two prompt lengths on one GPU provide
development evidence only. The historical short GPT diagnostic, cache
residency policies and multiple concurrent requests remain separate.

## Results

On the local RTX 4070 Ti SUPER the 16K compiled p50 fell from 523.99 ms
for Whole and 520.70 ms for Serial to 375.90 ms for Prefetch. The paired
changes were −28.26% and −27.73%. Torch took 377.31 ms. The two prefetch
implementations were within 1% of one another at p50 in each compiled
16K process. The compiled trace found that GPU kernels overlapped 44.2%
of active H2D time for Prefetch and 0% for Serial.

At 2K the compiled first-token median increased by 8.09% against Whole.
The eager completion p95 increased by 13.89%. The checked API stays
opt-in. The measurements support overlap at 16K on this machine and
provide no consistent evidence of a speed advantage over matched Torch
prefetch. See the Wiki for per-process results and the CPU replay.
