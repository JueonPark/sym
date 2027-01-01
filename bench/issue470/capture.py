"""Measure read-only upload analysis on captured inference fragments."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from reloc_torch import analyze_uploads, import_graph
from reloc_torch.recipe import AsyncH2DRecipe


def independent(x, y):
    a = x.to("cuda:0", non_blocking=True)
    p = torch.relu(a)
    b = y.to("cuda:0", non_blocking=True)
    return p + b, torch.sin(b)


def join_pair(x, y):
    a = x.to("cuda:0", non_blocking=True)
    p = torch.cat((a, a))
    b = y.to("cuda:0", non_blocking=True)
    return p, torch.sin(b)


def gpt_restore(*stored):
    # bench/beat_torch/compare.py, torch_whole restore_all, four K/V pairs.
    return tuple(t.transpose(0, 1).contiguous().to("cuda:0") for t in stored)


def qwen_restore(host):
    # bench/real_workloads/qwen.py, packed_torch up to cache construction.
    packed = host.to("cuda:0", non_blocking=True)
    return packed.transpose(1, 2).contiguous().unbind(0)


def measure(fn, inputs, rounds):
    captures = []

    def backend(gm, examples):
        captures.append((gm, examples))
        return gm.forward

    run = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
    actual = run(*inputs)
    (gm, examples), = captures
    expected = fn(*inputs)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b) and a.stride() == b.stride()
    original = gm.code
    imported = import_graph(gm, examples)
    report = analyze_uploads(gm, examples)
    samples = []
    for i in range(rounds + 5):
        start = perf_counter_ns()
        repeat = analyze_uploads(gm, examples)
        elapsed = perf_counter_ns() - start
        assert repeat == report
        if i >= 5:
            samples.append(elapsed)
    assert gm.code == original
    return dict(graph=original, analysis_ns=samples, report=asdict(report),
                imported=[c.tail for c in imported.candidates if isinstance(c.recipe, AsyncH2DRecipe)],
                excluded=[asdict(e) for e in imported.exclusions])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    torch.manual_seed(470)
    data = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), cases={})
    with torch.inference_mode():
        for fn, count, shape, pinned in (
                (independent, 2, (512, 512), True),
                (join_pair, 2, (512, 512), True),
                (gpt_restore, 8, (128, 16, 64), False),
                (qwen_restore, 1, (72, 2048, 8, 128), True)):
            inputs = [torch.randn(shape, dtype=torch.bfloat16, pin_memory=pinned) for _ in range(count)]
            data['cases'][fn.__name__] = measure(fn, inputs, args.rounds)
    with args.output.open('x') as f:
        json.dump(data, f, indent=2)


if __name__ == '__main__':
    main()
