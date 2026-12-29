"""Shared timing and provenance for checkpoint-backed CUDA workloads."""

import json
import math
import platform
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter_ns


def add_options(parser, *, warmup=1, rounds=3):
    parser.add_argument("--output", type=Path, required=True, help="New JSON output file")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=rounds)
    parser.add_argument("--warmup", type=int, default=warmup)


def cuda_environment(args):
    import pyreloc
    import torch

    if min(args.threads, args.rounds) < 1 or args.warmup < 0:
        raise ValueError("Use positive threads and rounds and a nonnegative warmup")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or not pyreloc.cuda_enabled:
        raise RuntimeError("CUDA-enabled PyTorch and Sym are required")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch, device


def checkpoint_revision(model, revision):
    if revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("A checkpoint revision must be a 40-character Hugging Face commit SHA")
        return revision
    from huggingface_hub import HfApi

    sha = HfApi().model_info(model).sha
    if sha is None or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"Could not resolve a checkpoint revision for {model}")
    return sha


def measure(torch, device, arms, requests, check, args, *, sym_stats, per_response=None, sym_response=None):
    """Validate every request, then rotate completed-request measurements."""
    names = tuple(arms)
    if not requests or names[0] == "sym" or "sym" not in arms:
        raise ValueError("Expected real requests, a reference arm, and a Sym arm")
    for request in requests:
        reference = arms[names[0]](request)
        for name in names[1:]:
            comparison = arms[name](request)
            check(comparison, reference)
            del comparison
        del reference
    torch.cuda.synchronize(device)

    rows = []
    for round_id in range(args.rounds):
        offset = round_id % len(names)
        for name in names[offset:] + names[:offset]:
            for request in requests[:args.warmup]:
                arms[name](request)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = sym_stats()["logical_transfers"] if name == "sym" else 0
            wire_before = sym_stats()["payload_bytes"] if name == "sym" else 0
            times, details = [], []
            for request in requests:
                start = perf_counter_ns()
                output = arms[name](request)
                torch.cuda.synchronize(device)
                times.append((perf_counter_ns() - start) / 1e6)
                if per_response is not None:
                    details.append(per_response(output))
                elif name == "sym" and sym_response is not None:
                    details.append(sym_response())
                del output
            row = {
                "round": round_id, "arm": name, "completed_ms": times, "p50_ms": median(times),
                "p95_ms": sorted(times)[math.ceil(.95 * len(times)) - 1],
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "response_metrics": details,
            }
            if name == "sym":
                counters = sym_stats()
                row["sym_transfers"] = counters["logical_transfers"] - before
                row["sym_payload_bytes"] = counters["payload_bytes"] - wire_before
                if row["sym_transfers"] < len(requests):
                    raise RuntimeError("A measured Sym request did not execute the required transfer")
            rows.append(row)
    return rows


def save_report(torch, device, args, **evidence):
    git = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    report = {
        "sym_revision": git.stdout.strip() if git.returncode == 0 else None,
        "platform": platform.platform(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "settings": vars(args),
        **evidence,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, default=str)
        output.write("\n")
