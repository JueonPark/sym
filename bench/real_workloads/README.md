# Evaluation on pretrained models and real data

Run these scripts from the repository root with the CUDA Sym environment from
[the integration guide](../../docs/torch-integration.md). All measured runs
use checkpoint weights and real request inputs. No script generates replacement
weights or feature tables at evaluation time. Shape limits are starting
settings for one RTX 4070 Ti SUPER (16 GiB). CUDA execution requires a pilot.

| Workload | Inference and data | Region and matched control | Admission on an RTX 4070 Ti SUPER |
| --- | --- | --- | --- |
| Real-ESRGAN x4plus | Official x4plus checkpoint, RGB photographs | D2H FP16 output and host widening. Compare upstream GPU widening, Torch host widening, GPU RGB8 packing, and Sym. | Probe small images, then try 4K output. |
| DETR-R50 | Official DETR weights, COCO val2017 mixed-aspect batches | Compare pinned host collation, compact Torch uploads with GPU padding, and Sym host pad plus upload. All arms use the same mask. | Batch two. Sym's selected path sends padded values. |
| GraphSAGE | OGB ogbn-products train/test splits and learned weights | Replay the same sampled test neighborhoods. Compare CPU gather, FP16 cast, and H2D with Sym's indexed program. | Keep the graph and feature table on the host. |
| CogVideoX-2B | Official Diffusers checkpoint, real prompts and matched generation seeds | Derive symmetric INT8 weights from the checkpoint once. Torch and Sym load the same packed bytes per denoiser block and run the same FP16 model. | Encode the prompts, release the text encoder, then use block offload and VAE tiling. |
| Qwen3-4B-Instruct-2507 | Official BF16 checkpoint and document/question pairs from SQuAD v2 | Compare packed Torch host hits, Sym grouped host hits, and Torch prefix recomputation. Measure completed time and time to first token. | Bound the host-cache prefix sizes. Executes a serial serving replay with Transformers. |

Record actual CUDA OOMs, runtime or input blockers, fallback reasons, and
neutral or negative measurements. Evaluate total completed-request latency
under identical input, numerical, and memory contracts. Time the transfer in
a separate diagnostic when needed to distinguish its cost from model compute.

## Real-ESRGAN pilot

Activate the CUDA Sym environment in
[the integration guide](../../docs/torch-integration.md). The script uses an
explicit Sym RGB8 download and requires a CUDA-enabled `pyreloc`. The
script loads the BasicSR 1.4.2 RRDBNet definitions and the official Real-ESRGAN
x4plus weights. Only the required network and helper definitions are read
from the upstream source. Pillow and NumPy provide the image preparation.

```sh
assets="$PWD/build/real-workload-assets/realesrgan"
mkdir -p "$assets"
for name in arch_util.py rrdbnet_arch.py; do
  curl -fL "https://raw.githubusercontent.com/XPixelGroup/BasicSR/v1.4.2/basicsr/archs/$name" \
    -o "$assets/$name"
done
curl -fL https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
  -o "$assets/RealESRGAN_x4plus.pth"
curl -fL https://raw.githubusercontent.com/pytorch/hub/3b54eaafd931b0c0f3ee2df391bb4be7ba6f1ca3/images/dog.jpg \
  -o "$assets/dog.jpg"
python -m bench.real_workloads.realesrgan \
  --assets "$assets" --image "$assets/dog.jpg" --size 320x180 \
  --rounds 1 --samples 2 --warmup 1 --output "$assets/pilot.jsonl"
```

For a first full run, use at least four rounds and several distinct RGB
photographs, adding one `--image` for each file. Specify `--size 320x180`,
`--size 640x360`, and `--size 960x540` with a fresh output path. The last
case produces 3840×2160 output. Save the Sym revision and the active build
identity with the output.

For byte consumers, `--sym-rgb8 gpu` (default) uses an optional Triton
kernel to clamp, scale in FP32 and round to nearest even in one pass. Sym
copies one byte per channel into fresh pinned host storage. Preparation
includes the first kernel launch and download. Use `--sym-rgb8 cpu` to run
without Triton. It retains the FP16 transfer and FP32 widening recipe and
finishes with vectorized CPU operations. Both runs include the same three
PyTorch controls. Floating-point recipes retain their original semantics.

All arms use one resident FP16 model, identical input tensors and GPU
computation, and require byte-identical RGB8 pixels before timing. The timer
begins with the normalized CPU image and ends with the materialized RGB8
image in host memory. Image decoding and encoding are outside this boundary.
The runner records raw warm times, p50/p95, D2H payload, Sym preparation and
dispatch, and the peak reported by the Torch CUDA allocator. The latter
excludes native allocations. It reports pilot results only for workloads
actually run and does not classify a win from the reduction in link bytes.

## DETR-R50 on COCO

This script uses the official converted Hugging Face checkpoint, Transformers,
and its image processor. Install compatible `transformers`, `torchvision`,
and Pillow alongside the CUDA Sym environment. Extract the official
[COCO downloads](https://cocodataset.org/#download) to a local data directory.
The validation images and `instances_val2017.json` provide the real input
content, image IDs, and aspect ratios. This is a completed detection
benchmark with logit/box checks. It does not calculate COCO mAP.

```sh
mkdir -p build/real-workload-results
python -m bench.real_workloads.detr \
  --images /data/coco/val2017 \
  --annotations /data/coco/annotations/instances_val2017.json \
  --batches 20 --output build/real-workload-results/detr.json
```

## GraphSAGE on ogbn-products

Prepare the artifact with Torch, OGB, PyTorch Geometric, and a compatible
PyG neighbor sampling extension (`pyg-lib` or `torch-sparse`). This can run
in a separate environment from Sym. The preparation loads
[ogbn-products](https://ogb.stanford.edu/docs/nodeprop/#ogbn-products),
trains the mean-aggregation network on the official train split, and saves
its learned weights and actual sampled test neighborhoods. The benchmark
needs only Torch and Sym and loads the artifact with `weights_only=True`.
Sampling and training are outside the inference timer. The benchmark uses
FP16 features and weights, with FP32 neighborhood reductions in both arms.

The default `--schedule trace304` reproduces #304 at 9 MiB. It checks the
entire frozen trace and sets two 4 MiB slots only when every FP16 fetch is
at least 16 MiB and the budget reaches 9 MiB. `--schedule legacy` keeps the
native heuristic. `--schedule whole` requires space for the entire wire.

With `--schedule auto`, the runtime chooses independently on each admitted
request. Only the trace304 control reads future payload sizes. The three
other modes default to 32 MiB. Use `--staging-mib` to change the live and
retained budgets together. Run 4, 8, 9, 18, 32 and 64 MiB separately with
`--pinning pinned` and `--pinning pageable`. An optional `--calibration`
file supplies [indexed schedule rates](../../docs/typed-h2d-pipeline.md#automatic-indexed-uploads).

The JSON records program preparation separately. Each measured auto call
has a decision in the Sym row's `response_metrics`, in request order. These
include the prediction, decision time in ns, actual copies and memory.
Decision time is already included in completed latency.

```sh
mkdir -p build/real-workload-assets build/real-workload-results
python -m bench.real_workloads.graphsage prepare \
  --data /data/ogb --artifact build/real-workload-assets/graphsage-products.pt
# Switch to the CUDA Sym environment for the benchmark.
python -m bench.real_workloads.graphsage benchmark \
  --artifact build/real-workload-assets/graphsage-products.pt \
  --schedule auto --staging-mib 32 --pinning pinned \
  --output build/real-workload-results/graphsage.json
```

## CogVideoX-2B

Use Diffusers 0.38.0, compatible Transformers, Accelerate, and the published
checkpoint. Supply a prompt file, one nonempty UTF-8 prompt per line.
For a public example, the [model card](https://huggingface.co/zai-org/CogVideoX-2b)
includes the prompt about a panda playing a guitar in a bamboo forest.
The measured boundary begins with the actual T5 prompt embeddings and
ends with decoded video frames. The INT8 representation is a single shared
offline conversion of the real checkpoint. This experiment compares the
two matched compact offload implementations, with blocking group loads.
The Torch control keeps its own pinned INT8 codes and FP32 scales in operand
order. The extra code copy costs one host byte per weight, outside the Sym
budget. Both arms prepack before timing. The report separates
`torch_control_pinned_bytes` from `sym_pinned_bytes`.
It does not establish parity with the unquantized model or compare against
Diffusers' native streamed group offload.

```sh
mkdir -p build/real-workload-results
python -m bench.real_workloads.cogvideo --prompts /data/video-prompts.txt \
  --steps 4 --frames 9 --width 720 --height 480 --rounds 1 \
  --output build/real-workload-results/cogvideo-pilot.json
```

Use fresh output filenames and wider prompt coverage for a scored run.
The defaults use 49 frames and 25 denoising steps.

This standalone process releases idle CUDA cache segments once after prompt
encoding and weight preparation, before validation of either arm. Setup time
includes that release. The JSON also reports its cost and the change in
reserved memory. Below 1024 MiB of free device memory at Sym request start,
the runner waits for the oldest block's compute event before loading a third
group. The threshold is a tuning parameter. Use `--keep-encoder-cache` to
exercise memory pressure and add `--min-free-mib 0` to reproduce the original
unbounded schedule. Check `limited_weight_groups` for the actual decision.

## Qwen3-4B host-prefix hits

Use Transformers 4.57.6 for the `DynamicCache` interface in this runner.
The official [SQuAD v2 development JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)
provides real document text and actual questions. The script tokenizes two
real questions per document, prefills their common prefix with the real
model, and packs the actual KV tensors in pinned RAM. Each timed request
restores that cache or recomputes it, then generates tokens with the same
resident Qwen weights. The packed Torch arm uses one H2D copy and a batched
GPU permutation per request. Sym restores the pinned `[N,S,H,D]` block with
one checked wire binding. Both Sym and `torch_view` pass transposed views
to `DynamicCache`. Callers needing dense `[H,S,D]` tensors can still use
`KVCacheSwap.restore`. The Sym transfer count here is the number of packed
groups in `sym_stats.wire_restore`. CPU tokenization and initial cache population
are outside the timed interval. This is a serial request replay with actual
inference, without SGLang integration or a continuous-batching claim.

```sh
mkdir -p build/real-workload-results
python -m bench.real_workloads.qwen --squad /data/squad/dev-v2.0.json \
  --documents 2 --min-prefix 128 --max-prefix 1024 --new-tokens 8 --rounds 1 \
  --output build/real-workload-results/qwen-pilot.json
```

DETR, CogVideoX, and Qwen resolve and record a specific Hugging Face commit
when `--revision` is omitted. To replay offline, pre-cache the checkpoint
and pass the same commit SHA. Keep JSON and media results under `build/`.

[Upstream Real-ESRGAN inference](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py) ·
[MLCommons assets](https://inference.mlcommons-storage.org/index.html) ·
[OGB datasets](https://ogb.stanford.edu/docs/nodeprop/)
