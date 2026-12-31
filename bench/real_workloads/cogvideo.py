"""CogVideoX-2B video generation with checkpoint-derived INT8 weight offload."""

import argparse
from collections import deque
from pathlib import Path
from time import perf_counter_ns

from .common import add_options, checkpoint_revision, cuda_environment, measure, save_report


MODEL = "zai-org/CogVideoX-2b"


class WeightWindow:
    """Limit outstanding Sym block consumers to two on a pressured GPU."""

    def __init__(self):
        self.pending = deque()

    @classmethod
    def for_request(cls, cuda, device, min_free_bytes):
        if min_free_bytes and cuda.mem_get_info(device)[0] < min_free_bytes:
            return cls()
        return None

    def before_load(self):
        if len(self.pending) == 2:
            self.pending.popleft().synchronize()

    def after_use(self, stream):
        # Loading the weights has already completed. Fence their last use
        # by the transformer so the next load can still overlap one block.
        self.pending.append(stream.record_event())


def layer_sources(torch, block, index, weights, device):
    """Snapshot the actual Linear weights, leaving shared small tensors resident."""
    shapes, scales, packed = {}, {}, []
    for path, child in block.named_modules():
        if not isinstance(child, torch.nn.Linear):
            continue
        weight = child.weight.detach().float()
        maxima = weight.abs().amax(dim=1)
        scale = torch.where(maxima == 0, torch.ones_like(maxima), maxima / 127)
        codes = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        name = f"{path}.weight"
        key = f"{index}.{name}"
        weights.prepare(key, codes.t().contiguous(), scale.contiguous())
        # Pin the same [out, in] codes once for the independent Torch control.
        packed.append(codes.contiguous().pin_memory())
        shapes[name] = key
        scales[key] = scale.pin_memory()
    if not shapes:
        raise ValueError(f"No checkpoint Linear matrices found in transformer block {index}")
    for name, param in block.named_parameters():
        if name not in shapes:
            parent, _, leaf = name.rpartition(".")
            module = block.get_submodule(parent) if parent else block
            setattr(module, leaf, torch.nn.Parameter(param.detach().to(device), requires_grad=False))
    for name, buffer in block.named_buffers():
        parent, _, leaf = name.rpartition(".")
        module = block.get_submodule(parent) if parent else block
        setattr(module, leaf, buffer.to(device))
    return shapes, scales, tuple(packed)


def install_blocks(torch, pipe, weights, fast_weights, device, mode):
    class OffloadedBlock(torch.nn.Module):
        def __init__(self, block, names, keys, scales, codes):
            super().__init__()
            self.block, self.names, self.keys, self.scales = block, names, keys, scales
            self.codes = codes

        def forward(self, *args, **kwargs):
            window = mode["window"]
            if window is not None:
                window.before_load()
            if mode["sym"]:
                loaded = fast_weights.load_many(self.keys)
            else:
                wire = [q.to(device, non_blocking=True) for q in self.codes]
                scales = [self.scales[key].to(device, non_blocking=True) for key in self.keys]
                loaded = [(q.float() * s[:, None]).half() for q, s in zip(wire, scales, strict=True)]
            overrides = dict(zip(self.names, loaded, strict=True))
            result = torch.func.functional_call(self.block, overrides, args, kwargs, strict=False)
            if window is not None:
                window.after_use(torch.cuda.current_stream(device))
            return result

    transformer = pipe.transformer
    for name, module in transformer.named_children():
        if name != "transformer_blocks":
            module.to(device)
    control_bytes = 0
    for index, block in enumerate(transformer.transformer_blocks):
        mapping, scales, codes = layer_sources(torch, block, index, weights, device)
        control_bytes += sum(t.nbytes for t in (*codes, *scales.values()))
        transformer.transformer_blocks[index] = OffloadedBlock(
            block, tuple(mapping), tuple(mapping.values()), scales, codes,
        )
    return control_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="UTF-8, one real text prompt per line")
    parser.add_argument("--revision", help="Checkpoint commit SHA; defaults to the current published commit")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prepared-gib", type=int, default=4)
    parser.add_argument("--keep-encoder-cache", action="store_true",
                        help="Skip the one-time release of idle CUDA allocations after setup")
    parser.add_argument("--min-free-mib", type=int, default=1024,
                        help="Limit Sym to two outstanding blocks below this much free VRAM (0 disables)")
    add_options(parser, warmup=0)
    args = parser.parse_args()
    if args.min_free_mib < 0:
        parser.error("--min-free-mib must be nonnegative")
    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts or min(args.steps, args.frames, args.width, args.height, args.prepared_gib) < 1:
        parser.error("Supply nonempty prompts and positive generation and memory limits")
    if args.width % 16 or args.height % 16 or (args.frames - 1) % 4:
        parser.error("CogVideoX uses width/height multiples of 16 and frame counts of 4k+1")
    torch, device = cuda_environment(args)
    import diffusers
    import numpy as np
    from diffusers import CogVideoXPipeline
    from reloc_torch import PreparedWireWeights
    from reloc_torch.fast import FastTransfers, FastWeights

    args.revision = checkpoint_revision(MODEL, args.revision)
    pipe = CogVideoXPipeline.from_pretrained(
        MODEL, revision=args.revision, torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    pipe.set_progress_bar_config(disable=True)
    setup_start = perf_counter_ns()
    mode = {"sym": False, "window": None}
    limit = args.prepared_gib << 30
    with torch.inference_mode(), PreparedWireWeights(device, dtype="float16", max_prepared_bytes=limit,
                                                     max_pinned_bytes=limit) as weights, FastTransfers(
        device, gather_threads=args.threads, contexts=1, max_scratch_bytes=128 << 20,
    ) as owner:
        # Encode the supplied prompts with the official text encoder. Both
        # timed arms begin with the same embeddings, so the text encoder can
        # be released before GPU denoising and VAE decoding.
        pipe.text_encoder.to(device)
        requests = []
        for index, prompt in enumerate(prompts):
            positive, negative = pipe.encode_prompt(prompt=prompt, device=device)
            requests.append((positive.cpu(), negative.cpu(), args.seed + index))
        del positive, negative
        pipe.register_modules(text_encoder=None)
        pipe.vae.to(device)
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        control_bytes = install_blocks(torch, pipe, weights, FastWeights(owner, weights), device, mode)
        # The standalone runner is finished with the text encoder. Return
        # idle segments once, before either arm validates or times a request.
        reserved_before = torch.cuda.memory_reserved(device)
        release_ms = 0.0
        if not args.keep_encoder_cache:
            start = perf_counter_ns()
            torch.cuda.empty_cache()
            release_ms = (perf_counter_ns() - start) / 1e6
        reserved_after = torch.cuda.memory_reserved(device)
        preparation_ms = (perf_counter_ns() - setup_start) / 1e6

        def generate(request, use_sym):
            positive, negative, seed = request
            mode["sym"] = use_sym
            mode["window"] = WeightWindow.for_request(
                torch.cuda, device, args.min_free_mib << 20,
            ) if use_sym else None
            generator = torch.Generator(device=device).manual_seed(seed)
            output = pipe(prompt_embeds=positive.to(device), negative_prompt_embeds=negative.to(device),
                          width=args.width, height=args.height, num_frames=args.frames,
                          num_inference_steps=args.steps, guidance_scale=6.0, generator=generator,
                          output_type="np")
            return output.frames

        def check(found, expected):
            if not np.isfinite(found).all():
                raise RuntimeError("CogVideoX produced nonfinite video data")
            np.testing.assert_allclose(found, expected, rtol=1e-3, atol=1e-3)

        def response_metrics(_):
            return {"limited_weight_groups": mode["window"] is not None,
                    "reserved_bytes": torch.cuda.memory_reserved(device)}

        rows = measure(torch, device, {"torch_int8_offload": lambda r: generate(r, False),
                                       "sym": lambda r: generate(r, True)},
                       requests, check, args, sym_stats=owner.stats, per_response=response_metrics)
        save_report(torch, device, args, model=MODEL, diffusers=diffusers.__version__, prompts=prompts,
                    scope="prompt embeddings to decoded video, no file encoding",
                    precision="per-output-row INT8 wire, float32 dequantize, FP16 compute",
                    torch_control_pinned_bytes=control_bytes, sym_pinned_bytes=weights.stats()["pinned_bytes"],
                    encoder_cache_release_ms=release_ms, reserved_before_release_bytes=reserved_before,
                    reserved_after_release_bytes=reserved_after,
                    preparation_ms=preparation_ms, sym_stats=owner.stats(), measurements=rows)


if __name__ == "__main__":
    main()
