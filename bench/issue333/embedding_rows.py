"""Read-only CPU token table with a separate GPU-resident eager control."""
import argparse
import json

import torch
import torch.nn.functional as F

from reloc_torch.compiler import CompilerClient
from reloc_torch.fx_import import import_graph

from .gather_rows import compare, diagnostics
from .padded_stack import device_events, warm


def case(weight, indices):
    return F.embedding(indices, weight, padding_idx=0).half().cuda()


def request(weight, indices, positions):
    return (case(weight, indices) + positions).relu()


def inputs():
    weight = torch.randn(4096, 128)
    ids = torch.randint(4096, (16, 128))
    ids[:, :3] = torch.tensor([0, 7, 7])
    return weight, ids


def resident_control(weight, ids, positions, profile):
    expected = request(weight, ids, positions)
    table, tokens = weight.cuda(), ids.cuda()

    def run():
        return request(table, tokens, positions)

    torch.testing.assert_close(run(), expected, rtol=0, atol=0, check_stride=True)
    return dict(case="resident_request", arm="eager", **warm(run),
                resident_bytes=table.nbytes + tokens.nbytes,
                cuda_events=device_events(run) if profile else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(353)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        weight, ids = inputs()
        positions = torch.randn(ids.size(1), weight.size(1), dtype=torch.float16, device="cuda:0")
        compare(case, (weight, ids), args.profile, cpu_allocations=True)
        compare(request, (weight, ids, positions), args.profile)
        candidate, = import_graph(torch.fx.symbolic_trace(case), (weight, ids)).candidates
        artifact = CompilerClient.from_environment().compile(candidate.recipe)
        print(json.dumps(diagnostics(artifact, weight, ids, reference=case)), flush=True)
        print(json.dumps(resident_control(weight, ids, positions, args.profile)))


if __name__ == "__main__":
    main()
