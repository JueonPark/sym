"""Broadcast a compact row of indices across a CPU matrix before H2D."""
import argparse
import json

import torch

from reloc_torch.compiler import CompilerClient
from reloc_torch.fx_import import import_graph

from .gather_rows import compare, diagnostics


def case(x, indices):
    return torch.take_along_dim(x, indices, dim=-1).half().cuda()


def request(x, indices, bias):
    return (case(x, indices) + bias).relu()


def inputs():
    return torch.randn(128, 256), torch.randint(256, (1, 64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(352)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x, ids = inputs()
        shape = (x.size(0), ids.size(1))
        bias = torch.randn(shape, dtype=torch.float16, device="cuda:0")
        compare(case, (x, ids), args.profile, cpu_allocations=True)
        compare(request, (x, ids, bias), args.profile)
        candidate, = import_graph(torch.fx.symbolic_trace(case), (x, ids)).candidates
        artifact = CompilerClient.from_environment().compile(candidate.recipe)
        result = diagnostics(artifact, x, ids, reference=case)
        result["expanded_index_bytes"] = ids.expand(shape).nbytes
        print(json.dumps(result))


if __name__ == "__main__":
    main()
