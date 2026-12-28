# CogVideoX row-scale restoration against intact Inductor

[Issue #409](https://github.com/JueonPark/sym/issues/409) asks whether to use
[the #359 rewrite](https://github.com/JueonPark/sym/pull/359) for real
per-row INT8 weights. **Keep the original Inductor graph in this experiment.**
It won all eight compiled comparisons. A benchmark-only decision before
compilation demonstrates the effect of keeping FX intact. This change
leaves the production row-scale path and explicit controls unchanged.

## Local results on 2026-12-28

Times in µs are medians of seven process medians. Restore returns the
FP16 weight on CUDA. Project includes restoration and the subsequent
linear layer. Both use the original pinned codes and FP32 scales. The
two compiled alternatives are the original graph and Sym + Inductor.
Eager is a diagnostic control. It was faster than either compiled option
for the small attention weight in both cases.

| Weight in block zero | Endpoint | Eager | Intact | #359 | Selected graph | Decision |
|---|---|---:|---:|---:|---:|---|
| ff.net.0.proj | Restore | 1167.23 | 791.12 | 1062.92 | 787.07 | Insufficient gain |
| ff.net.0.proj | Project | 1233.20 | 872.04 | 1178.11 | 860.51 | Insufficient gain |
| ff.net.2 | Restore | 1161.47 | 805.38 | 1056.27 | 807.03 | Unknown cost |
| ff.net.2 | Project | 1232.68 | 879.38 | 1173.71 | 873.73 | Unknown cost |
| attn1.to_q | Restore | 291.37 | 318.01 | 549.22 | 319.17 | Unknown cost |
| attn1.to_q | Project | 309.52 | 334.77 | 604.02 | 340.99 | Unknown cost |
| norm1.linear | Restore | 428.85 | 410.36 | 670.88 | 416.85 | Unknown cost |
| norm1.linear | Project | 460.98 | 445.19 | 735.21 | 447.49 | Unknown cost |

The six unseen weight/endpoint pairs all had `baseline_cost_unknown`.
Keeping FX was correct in each. These data provide no evidence that
the evaluator can predict a win on a new shape.

| Held-out result against the faster compiled graph | Median | Nearest-rank p95 |
|---|---:|---:|
| Forced time of the selected path, regret | 0% | 0% |
| Separately timed selected graph, warm regret | 0.44% | 1.86% |
| Warm regret charging selection over 40 calls | 1.64% | 3.34% |
| Signed warm loss | 1.97 µs | 6.49 µs |

Regret is `100 × (time / best compiled time − 1)`. Independent samples
of the same path can give negative loss. With six cases p95 is the maximum.
One-time selection medians ranged from 164 to 199 µs on the unseen pairs.
The 40-call calculation adds each process's selection time divided by 40
to its warm median. First executions including compilation are separate
in the replay. Compiler caches may persist between processes.

Five of six unseen cases exceeded the p95 margin against intact FX in
at least one process. The margin is the larger of 10 µs and 5% of that
process's intact p95. This small study cannot certify a production tail
bound. No unseen case benefited from rewriting. Retain the existing
defaults and evaluate predictive estimates separately under
[#422](https://github.com/JueonPark/sym/issues/422).

## Protocol and execution checks

Use the [#359 input and functions](../issue333/row_scale.py) on four
checkpoint matrices of shapes 7680×1920, 1920×7680, 1920×1920 and
11520×512 respectively. Quantize once per case outside timing. For each
projection use the actual bias and one seeded, GPU-resident FP16 activation
of shape 1×128×input width. No checkpoint loading, quantization or video
generation is timed. The test covers a ready producer and one group at a
time on a nondefault stream. Synchronize before timing and after each call.

Seven fit processes measure only ff.net.0.proj for both endpoints. The
shared C++ evaluator uses the min, median and max of those process medians
as exact completed evidence. It compares the intact graph with
`typed.v1/h2d/cpu_stages_cuda_stages@0`. Weight key, checkpoint,
endpoint, shape, build and target scope the evidence. The choice requires
a conservative saving above both 10 µs and 5% of the baseline lower bound.
Seven fresh processes add the three held-out weights and independently
compile the selected graph. All compiled arms use fullgraph, static shapes
and Inductor. Each process randomizes arms within each block, measuring
one first call, three warm-ups and 40 warm blocks per case.

The collector checks FP16 bits, dtype, device and strides against eager.
Replay verifies the original and rewritten FX, including the linear consumer,
dispatch counts, copies, payload, decisions and timings. The 10,640 warm
calls are part of 11,704 calls including setup and warm-ups. The #359
control performed 3,080 native executions with zero fallbacks, 6,160 copies
and 33,229,701,120 payload bytes. For the matched restore, peak additional
Torch CUDA allocation was 44,267,520 bytes intact and 29,491,200 bytes
with Sym. The latter also used 16,838,656 bytes of native scratch across
host and device, outside Torch accounting. The allocator delta alone
cannot establish a memory saving.

One RTX 4070 Ti SUPER and Ryzen 7 7800X3D under WSL2, driver 617.42,
Torch 2.14.0+cu126, CUDA 12.6, Python 3.14.7, eight threads. These results
do not qualify overlapped execution, another machine or full-model latency.

## Reproduce

Check out the [measured source](https://github.com/JueonPark/sym/tree/2ac1d28d330af40607f8466e9cb0439039ae711d)
and put a CPU build of pyreloc and reloc_torch on `PYTHONPATH`. The
[versioned Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-409-row-scale-version-1) contains
the raw measurements and reference summary. CPU replay needs no model files.

```sh
downloads=$(mktemp -d)
base=https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/evaluation-issue409-row-scale-2026-12-28-v1
archive="$downloads/sym-issue409-row-scale-2026-12-28-v1.tar.gz"
curl -fsSL "$base/sym-issue409-row-scale-2026-12-28-v1.tar.gz.part-001" -o "$archive"
printf '%s  %s\n' 'be21670c85dd06c4e4eb975aa0c933393da23be0024d2901d1405851632b1e67' "$archive" | sha256sum -c - &&
  tar -xzf "$archive" -C "$downloads"
data="$downloads/sym-issue409-row-scale-2026-12-28-v1"
(cd "$data" && sha256sum -c SHA256SUMS)
python -m bench.issue401.row_scale replay "$data" > "$downloads/replay.json"
cmp "$data/summary.json" "$downloads/replay.json"
```

For a fresh run use the CUDA build with Torch and safetensors 0.8.0,
set `SYM_OPT` and `SYM_RELOC_EXPORT` and point `CHECKPOINT` to
`transformer/diffusion_pytorch_model.safetensors` from
`zai-org/CogVideoX-2b` revision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`.
The collector verifies its SHA-256 before measurement.

```sh
fresh=$(mktemp -d)
python -m bench.issue401.row_scale collect "$fresh" --checkpoint "$CHECKPOINT"
python -m bench.issue401.row_scale replay "$fresh" > "$fresh/summary.json"
```
