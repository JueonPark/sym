import pytest
import torch

from reloc_torch import compat, import_graph


@pytest.mark.parametrize("method,source,dest", [
    ("half", torch.float, torch.half), ("float", torch.half, torch.float),
    ("bfloat16", torch.float, torch.bfloat16), ("float", torch.bfloat16, torch.float),
])
def test_equivalent(method, source, dest):
    x = torch.ones(4, 5, dtype=source)
    for capture in (torch.fx.symbolic_trace, lambda f: compat.symbolic_capture(f, x)):
        def recipe(cast):
            graph = capture(lambda t: torch.ops.aten._to_copy.default(
                cast(t), device=torch.device("cuda:0")))
            candidate, = import_graph(graph, (x,)).candidates
            return candidate.recipe
        assert recipe(lambda t: getattr(t, method)()) == recipe(lambda t: t.to(dtype=dest))


def test_indexed_and_exclusions():
    x = torch.ones(3, 4, 5, 6)
    graph = torch.fx.symbolic_trace(lambda t, i: t.index_select(0, i).half().cuda())
    candidate, = import_graph(graph, (x, torch.tensor([2, 0, 2]))).candidates
    assert candidate.index == "i"
    for fn, reason in [
        (lambda t: t.half(memory_format=torch.channels_last).cuda(), "unsupported_memory_format"),
        (lambda t: t.float().cuda(), "same_device_transfer"),
        (lambda t: t.half().bfloat16().cuda(), "typed_transform_unavailable"),
    ]:
        report = import_graph(torch.fx.symbolic_trace(fn), (x,))
        assert not report.candidates and reason in {e.reason for e in report.exclusions}
