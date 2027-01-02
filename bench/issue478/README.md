# Logical consumer partitions

Inside an inference capture, call
`RelocBackend(compute_backend="inductor").consumer_partitions(gm, example_inputs)`
on an open backend. The query returns the intact FX graph first. Inspect
`rejection` when this is the only variant. The normal backend never runs
the alternatives. A successful query also returns two unbound host programs
(serial and one group ahead) sharing the same pure Inductor regions.

The compiler uses [source read maps](../issue477) for a single static
nonblocking upload. Reads must occur in increasing source order with
disjoint spans. It groups consecutive consumers into at most eight regions
by count, a bound for this experiment. Each `[begin, end)` is in source
elements. The direct ranges cover all input bytes, including gaps. A
region takes a flat, zero-storage-offset backing and reads each window at
`offset - begin` with its original source strides. The group boundary
defines readiness. Physical DMA chunking is a separate decision.

The proof accepts a closed set of uses. A private contiguous conversion
or same-dtype empty concatenation can disappear before a fresh append with
a compatible contiguous tail. Plain strided reads can feed sin and relu.
Unknown effects, mutations, escaping views, shared ranges, whole-tensor
reads and unsupported layouts keep the original graph. Live pinning,
source stability, device and stream compatibility and safe slot reuse
still require checks before execution. The logical peak byte counts
exclude outputs, allocator overhead and staging.

## Reproduce the compiler comparison

Use a CUDA-enabled build with the repository root and built Python modules
on `PYTHONPATH`, and matching `SYM_OPT` and `SYM_RELOC_EXPORT`. From the root
run the following in a shell with a fresh output directory.

```sh
out=$(mktemp -d)
for i in 1 2 3; do
    TORCH_LOGS=output_code TORCHINDUCTOR_CACHE_DIR="$out/cache-$i" \
    TORCHINDUCTOR_COMPILE_THREADS=3 OMP_NUM_THREADS=8 \
    python -m bench.issue478.capture "$out/run-$i.json" 2>"$out/run-$i.log"
done
```

The synthetic BF16 restore uses 72 slots and a shared append tensor. The
FP32 example reads two windows of a stepped matrix transpose. Dynamo
captures each ordinary function once. The runner compiles the original
graph, then each derived region once, checks exact values and strides
against eager FX, and overwrites released slots. It uses synchronous
reference copies outside the region compilers.

`extra_setup_pct` is 100 times (partition lowering + all region compiles)
divided by intact Inductor compile time. Lowering includes read analysis.
The separately timed analysis is diagnostic only. These compiler calls
exclude Dynamo capture, binding, copies and execution. They measure the
cost of preparing both paths. They cannot predict request latency.

See [measurements, wrapper audit and replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-478)
for the recorded runs and a separate full Qwen graph safety check.
