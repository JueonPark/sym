"""Matched, completed Real-ESRGAN x4plus inference on RGB photographs."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns


def load_model(torch, assets, device):
    # Select the upstream network and its helper definitions without importing
    # BasicSR's training, torchvision, or deformable-convolution dependencies.
    scope = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "init": torch.nn.init,
        "_BatchNorm": torch.nn.modules.batchnorm._BatchNorm,
    }
    files = (
        ("arch_util.py", ("default_init_weights", "make_layer", "pixel_unshuffle")),
        ("rrdbnet_arch.py", ("ResidualDenseBlock", "RRDB", "RRDBNet")),
    )
    for name, required in files:
        path = assets / name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = [
            node for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in required
        ]
        if {node.name for node in definitions} != set(required):
            raise ValueError(f"Missing official BasicSR definitions in {path}")
        for node in definitions:
            if isinstance(node, ast.ClassDef):
                node.decorator_list = []
        module = ast.Module(body=definitions, type_ignores=[])
        exec(compile(module, str(path), "exec"), scope)
    model = scope["RRDBNet"](3, 3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    checkpoint = torch.load(assets / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["params_ema"] if "params_ema" in checkpoint else checkpoint["params"],
                          strict=True)
    return model.eval().to(device=device, dtype=torch.float16)


def image_tensor(torch, path, size):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"{path} must be an 8-bit RGB photograph")
        pixels = np.asarray(ImageOps.fit(image, size, Image.Resampling.LANCZOS), dtype=np.float32)
    pixels /= 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().unsqueeze(0)


def sym_program(owner, gpu_result):
    from reloc_torch.recipe import Cast, Recipe, TensorSpec
    from reloc_torch.symbolic import Const

    shape = tuple(map(Const, gpu_result.shape))
    strides = tuple(map(Const, gpu_result.stride()))
    source = TensorSpec(shape, strides, Const(0), "float16")
    destination = TensorSpec(shape, strides, Const(0), "float32")
    recipe = Recipe(source, (Cast("float32", "exact"),), destination, "d2h")
    return owner.typed(recipe, gpu_result, policy="original_cpu")


def cpu_rgb8(widened):
    import numpy as np

    return np.rint(widened.clamp_(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def vectorized_rgb8(torch, widened):
    pixels = widened.clamp_(0, 1).mul_(255).round_().to(torch.uint8)
    return pixels.permute(1, 2, 0).numpy()


def transfers(torch, owner, program):
    arms = {
        "torch_gpu_widen": lambda x: cpu_rgb8(x.float().cpu()),
        "torch_cpu_widen": lambda x: cpu_rgb8(x.cpu().float()),
        "torch_gpu_rgb8": lambda x: (
            x.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().permute(1, 2, 0).numpy()
        ),
    }
    if program is None:
        arms["sym_gpu_rgb8"] = lambda x: owner.download_rgb8(x).permute(1, 2, 0).numpy()
    else:
        arms["sym_cpu_widen"] = lambda x: vectorized_rgb8(torch, program.execute(x))
    return arms


def forward(model, image, device):
    # Identical input and GPU compute in every arm. The explicit dense layout
    # is part of the fixture and is charged to every completed request.
    return model(image.to(device=device, dtype=model.conv_first.weight.dtype))[0].contiguous()


def run_size(torch, args, model, device, size):
    import numpy as np
    from reloc_torch.fast import FastTransfers

    inputs = [image_tensor(torch, path, size) for path in args.image]
    with torch.inference_mode(), FastTransfers(device, gather_threads=args.threads, contexts=1) as owner:
        example = forward(model, inputs[0], device)
        torch.cuda.synchronize(device)
        start = perf_counter_ns()
        if args.sym_rgb8 == "gpu":
            # Compile and warm the fused kernel outside the measurement.
            owner.download_rgb8(example)
            program = None
            dispatch = {"implementation": "triton_rgb8_d2h"}
        else:
            program = sym_program(owner, example)
            dispatch = program.selection
        preparation_ns = perf_counter_ns() - start
        postprocess = transfers(torch, owner, program)
        arms = tuple(postprocess)
        del example
        for image in inputs:
            result = forward(model, image, device)
            if not torch.isfinite(result).all().item():
                raise RuntimeError("Non-finite model output")
            expected = postprocess["torch_gpu_widen"](result)
            for arm, convert in postprocess.items():
                if not np.array_equal(convert(result), expected):
                    raise RuntimeError(f"{arm} produced different RGB8 pixels at {size}")
        del result

        rows = []
        # Balanced order over four rounds: each path occupies each position once.
        order = (0, 1, 3, 2)
        for round_id in range(args.rounds):
            for arm_index in order:
                arm = arms[(arm_index + round_id) % len(arms)]
                convert = postprocess[arm]
                for image in inputs:
                    for _ in range(args.warmup):
                        convert(forward(model, image, device))
                stats_before = owner.stats()
                samples = []
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                for sample in range(args.samples):
                    image = inputs[sample % len(inputs)]
                    start = perf_counter_ns()
                    pixels = convert(forward(model, image, device))
                    samples.append(perf_counter_ns() - start)
                    del pixels
                stats_after = owner.stats()
                width, height = size
                values = 3 * (4 * width) * (4 * height) * args.samples
                if arm.startswith("sym_"):
                    completed = stats_after["logical_transfers"] - stats_before["logical_transfers"]
                    if completed != args.samples:
                        raise RuntimeError(f"Sym completed {completed} of {args.samples} transfers")
                    wire_bytes = stats_after["payload_bytes"] - stats_before["payload_bytes"]
                    if wire_bytes != values * (1 if args.sym_rgb8 == "gpu" else 2):
                        raise RuntimeError(f"Unexpected {arm} payload of {wire_bytes} bytes")
                else:
                    bytes_per_value = {"torch_gpu_widen": 4, "torch_cpu_widen": 2, "torch_gpu_rgb8": 1}[arm]
                    wire_bytes = values * bytes_per_value
                torch.cuda.synchronize(device)
                rows.append({
                    "round": round_id, "arm": arm, "elapsed_ns": samples,
                    "p50_ms": median(samples) / 1e6,
                    "p95_ms": sorted(samples)[math.ceil(.95 * len(samples)) - 1] / 1e6,
                    "wire_payload_bytes": wire_bytes,
                    "wire_bytes_basis": "runtime counter" if arm.startswith("sym_") else "tensor size",
                    "torch_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                })
        return {
            "input_width_height": size, "status": "complete", "sym_preparation_ns": preparation_ns,
            "sym_dispatch": dispatch, "sym_stats": owner.stats(), "measurements": rows,
        }


def image_size(value):
    try:
        width, height = map(int, value.lower().split("x"))
        if min(width, height) < 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected positive WIDTHxHEIGHT") from error
    return width, height


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--image", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("--size", action="append", type=image_size)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sym-rgb8", choices=("gpu", "cpu"), default="gpu",
                        help="Pack bytes with Triton before D2H or widen and convert on the CPU")
    args = parser.parse_args()
    if min(args.rounds, args.warmup, args.samples, args.threads) < 1:
        parser.error("rounds, warmup, samples and threads must be positive")

    import torch
    import pyreloc

    if not torch.cuda.is_available() or not pyreloc.cuda_enabled:
        parser.error("This evaluation requires CUDA-capable PyTorch and Sym")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_model(torch, args.assets, device)
    paths = [args.assets / name for name in ("arch_util.py", "rrdbnet_arch.py", "RealESRGAN_x4plus.pth")]
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps({
            "model": "Real-ESRGAN x4plus", "python": sys.version, "torch": torch.__version__,
            "sym_rgb8": args.sym_rgb8,
            "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
            "gpu_free_total_after_model": torch.cuda.mem_get_info(device), "threads": args.threads,
            "rounds": args.rounds, "warmup_per_image": args.warmup, "samples_per_round": args.samples,
            "asset_sha256": {str(path): sha256(path) for path in paths + args.image},
        }), file=output, flush=True)
        completed = 0
        for size in args.size or [(320, 180), (640, 360)]:
            try:
                result = run_size(torch, args, model, device, size)
            except torch.OutOfMemoryError as error:
                result = {"input_width_height": size, "status": "cuda_oom", "error": str(error)}
            else:
                completed += 1
            print(json.dumps(result), file=output, flush=True)
            print(f"{size}: {result['status']}", flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
