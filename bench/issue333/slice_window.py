"""Positive-step row sampling. Run with python -m bench.issue333.slice_window."""
import json

import torch

from reloc_torch.compiler import CompilerClient
from reloc_torch.fx_import import import_graph
from reloc_torch.mlir_emit import emit_mlir
from reloc_torch.resources import TransferResources
from reloc_torch.transport import execute_transfer, prepare_transfer

from .measure import measure


def sample(x):
    return x[1::2]


def benchmark(view, x):
    def transfer(x):
        return view(x).to("cuda:0")

    def materialized(x):
        return view(x).contiguous().to("cuda:0")

    def request(x):
        return torch.relu(transfer(x))

    print(json.dumps({"case": "transfer"}))
    measure(transfer, (x,), controls={"materialized": materialized})
    print(json.dumps({"case": "transfer_and_relu"}))
    measure(request, (x,))

    # Account for the native staging allocation separately from the Torch
    # buffer in the materialized control. The source span can contain gaps.
    gm = torch.fx.symbolic_trace(transfer)
    candidate, = import_graph(gm, (x,)).candidates
    artifact = CompilerClient.from_environment().compile(candidate.recipe)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), TransferResources() as owner:
        source = view(x)
        copy = source.contiguous()
        prepared = prepare_transfer(artifact, x, torch.device("cuda:0"))
        assert prepared.source_view.base == x.data_ptr()
        assert prepared.bound.total_bytes == copy.nbytes
        out = execute_transfer(prepared, resources=owner)
        torch.testing.assert_close(out.cpu(), copy, check_stride=True, rtol=0, atol=0)
        print(json.dumps(dict(mlir=emit_mlir(candidate.recipe), results=artifact.manifest["results"],
                              axes=artifact.decoded_plan.transfer_axes, input_bytes=x.nbytes,
                              offset_bytes=prepared.source_view.offset_bytes,
                              source_span_bytes=prepared.source_span_bytes,
                              transfer_bytes=prepared.bound.total_bytes,
                              control_copy_bytes=0 if copy is source else copy.untyped_storage().nbytes(),
                              staging=prepared.staging, resources=owner.stats())))


if __name__ == "__main__":
    benchmark(sample, torch.arange(4096 * 1024, dtype=torch.float32).reshape(4096, 1024) - 2**21)
