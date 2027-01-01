"""Registration-only ablation on the same warmed B1 wrapper and graph handle."""
import argparse
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load
from bench.issue333.padded_stack import pixels
from .placement import COMPACT, Placement


def measure(study, batch, rng, blocks):
    torch._dynamo.reset()
    owner = study.backend(COMPACT)
    try:
        expected = pixels(*batch.images)
        run = torch.compile(pixels, backend=owner, fullgraph=True, dynamic=False)
        run(*batch.images)
        packet = torch.ops.reloc_torch.compact_stack
        operators = {"custom_op": packet.default, "cpp": torch.ops.bench459.compact_stack.default}
        before = torch.ops.bench459.calls()
        rows = []
        for i in range(5 + blocks):
            row = {}
            for arm in rng.sample(list(operators), 2):
                # The compiled wrapper resolves packet.default at run time.
                with patch.object(packet, "default", operators[arm]):
                    actual, ms, _, submit = study.timer(lambda: run(*batch.images))
                torch.testing.assert_close(actual, expected, check_stride=True, rtol=0, atol=0)
                if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                    raise ValueError("changed pixel bits")
                del actual
                row[arm] = dict(complete_us=ms*1000, submit_us=submit)
            if i >= 5:
                rows.append(row)
        stats = owner.stats()
        calls = 1 + 2*(5+blocks)
        if (torch.ops.bench459.calls() - before != blocks+5
                or stats["runtime_executions"] != calls or stats["compact_stack_copy_calls"] != 2*calls
                or stats["fallbacks"] or stats["inductor_compiles"] != 1):
            raise ValueError("unexpected preparation, recompilation or submission")
        return rows
    finally:
        owner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--seed", type=int, default=459)
    args = parser.parse_args()
    load(name="bench459", sources=[str(Path(__file__).with_name("Register.cpp"))],
         extra_cflags=["-O2", "-std=c++20"], is_python_module=False)
    rng = random.Random(args.seed)
    study = Placement()
    torch.set_num_threads(study.execution["threads"])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        (_, batches), _ = study.load(args.assets)
        print(json.dumps({i: measure(study, batches[i], rng, 40)
                          for i in rng.sample(range(len(batches)), len(batches))}))
