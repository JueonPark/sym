"""Paired Qwen3 host-prefix hits with a CPU KV cache between every token."""
import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter_ns as clock
from uuid import uuid4

import torch
from transformers import DynamicCache

from bench.real_workloads.qwen import pack_cache
from reloc_torch.fast import FastTransfers, KVCacheSwap


class TorchWindow:
    """Independent packed PyTorch control, with optional one-group lookahead."""

    def __init__(self, prefix, capacity, group, side):
        self.blocks = prefix.split(2 * group)
        self.group = group
        self.main = torch.cuda.current_stream()
        self.io = side or self.main
        self.length = prefix.size(1)
        self.used = 0
        self.host = torch.empty((len(self.blocks), capacity, 2*group, *prefix.shape[2:]),
                                dtype=prefix.dtype, pin_memory=True)
        self.slots = [(torch.empty_like(self.blocks[0], device="cuda"),
                       torch.empty_like(self.host[0], device="cuda")) for _ in range(min(2, len(self.blocks)))]
        self.io.wait_stream(self.main)

    def load(self, i):
        block, tail = self.slots[i % 2]
        with torch.cuda.stream(self.io):
            block.copy_(self.blocks[i], non_blocking=True)
            if self.used:
                tail[:self.used].copy_(self.host[i, :self.used], non_blocking=True)
            return self.io.record_event()

    @contextmanager
    def step(self, count):
        self.ready = self.load(0)
        self.end = self.used + count
        yield
        self.length += count
        self.used = self.end

    def update(self, layer, k, v):
        i, j = divmod(layer, self.group)
        if j == 0:
            self.main.wait_event(self.ready)
            if i + 1 < len(self.blocks):
                self.ready = self.load(i + 1)
        block, tail = self.slots[i % 2]
        output = []
        for index, new in enumerate((k, v), 2*j):
            tail[self.used:self.end, index].copy_(new.transpose(0, 1))
            output.append(torch.cat((block[index].transpose(0, 1),
                                     tail[:self.end, index].transpose(0, 1)), dim=1))
        if j + 1 == self.group:
            self.io.wait_stream(self.main)
            with torch.cuda.stream(self.io):
                self.host[i, self.used:self.end].copy_(tail[self.used:self.end], non_blocking=True)
        return output

    def close(self):
        self.io.synchronize()


class AttentionCache(DynamicCache):
    """Use the model's original attention and mask with a single growing prefix."""

    def __init__(self, window):
        super().__init__()
        self.window = window

    def get_seq_length(self, layer_idx=0):
        return self.window.length

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.window.length + cache_position.numel(), 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = self.window.update(layer_idx, key_states[0], value_states[0])
        return k.unsqueeze(0), v.unsqueeze(0)


def run(model, swap, prefix, suffix, side, group, tokens, arm):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    capacity = suffix.numel() + tokens - 1
    start = clock()
    if arm in ("whole", "torch"):
        window = TorchWindow(prefix, capacity, prefix.size(0)//2 if arm == "whole" else group,
                             None if arm == "whole" else side)
    else:
        window = swap.layerwise(prefix, group_layers=group, prefetch=arm == "prefetch",
                                max_new_tokens=capacity)
    cache = AttentionCache(window)
    setup = clock() - start
    ids = []
    try:
        x = suffix
        for i in range(tokens):
            with window.step(x.numel()):
                logits = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            x = logits[:, -1].argmax(dim=-1, keepdim=True)
            ids.append(x.item())
            if i == 0:
                first = clock() - start
    finally:
        window.close()
    torch.cuda.synchronize()
    elapsed = clock() - start
    peak = torch.cuda.max_memory_allocated() - baseline
    stats = window.stats() if arm in ("serial", "prefetch") else {}
    return dict(setup_us=setup/1000, ttft_us=first/1000, completed_us=elapsed/1000, ids=ids,
                decode_us=(elapsed-first)/1000/(tokens-1), peak_bytes=peak, stats=stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 16384])
    p.add_argument("--group", type=int, default=3)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="compile decoder layers around eager KV updates")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.tokens < 2 or args.group <= 0 or 36 % args.group or args.rounds < 1 or args.warmups < 1:
        p.error("need two or more tokens, a divisor of 36 layers and positive rounds")
    # Reuse the pinned long-document inputs and model revision from #302.
    from importlib.util import find_spec
    spec = find_spec("common")
    if spec is None or sha256(Path(spec.origin).read_bytes()).hexdigest() != (
            "c967014f6599ed6051a76b58f04e2371bd2e3e2f44910d8e41d7c0ca5f8f668a"):
        raise ValueError("expected the #302 v2 common.py")
    import common
    if args.compile:
        # Prevent one graph variant per integer layer index.
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        AttentionCache.update = torch.compiler.disable(AttentionCache.update)
    common.config()
    requests = common.requests(args.lengths, n=1)
    model = common.load_model()
    rng = random.Random(249 + args.seed)
    arms = ["whole", "torch", "serial", "prefetch"]
    report = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), model=common.REV,
                  compiled=args.compile, warmups=args.warmups, profiled=args.profile,
                  seed=args.seed, process=uuid4().hex, group=args.group, tokens=args.tokens, cases={})
    side = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), FastTransfers(
            "cuda:0", contexts=1, max_scratch_bytes=3 << 30) as owner:
        swap = KVCacheSwap(owner, common.HEADS, common.DIM, dtype="bfloat16")
        for length in args.lengths:
            item, = requests[length]
            suffix = item["tail"].cuda()
            prefill = common.forward(model, item["prefix"].cuda())
            prefix = pack_cache(torch, prefill.past_key_values)
            # Compare every offloaded token to the resident Hugging Face cache.
            ref = []
            x = suffix
            for _ in range(args.tokens):
                prefill = common.forward(model, x, prefill.past_key_values)
                x = common.token(prefill)
                ref.append(x.item())
            del prefill
            if args.compile:
                for layer in model.model.layers:
                    layer.compile(dynamic=True, backend="inductor")
            case = report["cases"][length] = dict(qid=item["qid"], prompt_sha=item["prompt_sha"],
                                                  reference=ref, suffix=suffix.numel(), blocks=[], first={})
            for r in range(-args.warmups, args.rounds):
                block = {}
                rng.shuffle(arms)
                for arm in arms:
                    tag = f"249:{length}:{arm}:{r}"
                    with torch.cuda.nvtx.range(tag) if args.profile and r >= 0 else nullcontext():
                        row = run(model, swap, prefix, suffix, side, args.group, args.tokens, arm)
                    if row["ids"] != ref:
                        raise ValueError(f"greedy token mismatch in {tag}: {row['ids']} vs {ref}")
                    block[arm] = row
                if r == -args.warmups:
                    case["first"] = block
                if r >= 0:
                    case["blocks"].append(block)
                print(length, r, {k: round(v["completed_us"]/1000, 2) for k, v in block.items()}, flush=True)
            del prefix
            if args.compile:
                for layer in model.model.layers:
                    layer._compiled_call_impl = None
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
