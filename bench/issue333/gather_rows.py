"""Matrix gather, FP16 cast and blocking H2D with live CPU indices."""
import argparse
import json
from statistics import median

import torch
import pyreloc

from reloc_torch import RelocBackend
from reloc_torch.index_select import index_snapshot
from reloc_torch.transport import _storage_view

from .padded_stack import device_events, timed, warm


def case(x, indices):
    return torch.gather(x, -1, indices).half().cuda()


def request(x, indices, bias):
    return (case(x, indices) + bias).relu()


def inputs():
    return torch.randn(128, 256), torch.randint(256, (128, 64))


def diagnostics(artifact, x, ids, reference=case):
    """Separate index preparation and native gather/cast/upload outside graph timing."""
    view = _storage_view(x, "host", -1)
    bindings = artifact.bind_values(x, ids)
    plan = artifact.decoded_plan

    def prepare():
        data = index_snapshot(ids)[1]
        bound = pyreloc.bind_indexed(plan, bindings, ("int64", list(ids.shape), data))
        return pyreloc.prepare_index_select_program(bound, view)

    expected = reference(x, ids)
    out = torch.empty_like(expected)
    destination = _storage_view(out, "cuda", out.device.index)
    stream = torch.cuda.current_stream().cuda_stream
    samples = []
    for step in range(23):
        program, prep_ms, _ = timed(prepare)
        native = pyreloc.prepare_dispatch(program, view, destination, "h2d")
        report, execute_ms, _ = timed(lambda: pyreloc.execute_dispatch(
            native, caller_stream=stream, gather_threads=8, owners=(x, out)))
        if step >= 3:
            samples.append((prep_ms, execute_ms))
    torch.testing.assert_close(out, expected, rtol=0, atol=0, check_stride=True)
    assert report["parameter_bytes"] == ids.nbytes
    return dict(index_bytes=report["parameter_bytes"], wire_bytes=report["payload_bytes_transferred"],
                **{key: dict(p50_ms=median(series), p95_ms=sorted(series)[18])
                   for key, series in zip(("snapshot_bind_prepare", "gather_cast_upload"), zip(*samples))})


def compare(fn, args, profile, *, cpu_allocations=False, operand_bytes="index_bytes"):
    expected = fn(*args)
    for arm in ("eager", "inductor", "sym"):
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend="inductor")
        graphs = []

        def capture(gm, values):
            run = backend(gm, values)
            graphs.append([gm.code, run.rewritten.code])
            return run

        def first():
            nonlocal run
            run = fn if arm == "eager" else torch.compile(
                fn, backend="inductor" if arm == "inductor" else capture,
                dynamic=False, fullgraph=True)
            return run(*args)

        run = None
        try:
            result, cold, _ = timed(first)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)
            del result
            measurements = warm(lambda: run(*args))
            stats = backend.stats()
            if arm == "sym":
                assert stats["plan_compiles"] == stats["replaced_regions"] == 1
                assert stats["folded_executions"] == stats["native_executions"] == 24
                assert stats["typed_payload_bytes"] == 24 * expected.nbytes
                assert not stats["fallbacks"]
            events = device_events(lambda: run(*args)) if profile else None
            allocations = {}
            if profile and cpu_allocations:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                            profile_memory=True) as trace:
                    run(*args)
                    torch.cuda.synchronize()
                allocations["cpu_allocations"] = [
                    (e.name, e.self_cpu_memory_usage) for e in trace.events()
                    if e.self_cpu_memory_usage > 0]
            print(json.dumps(dict(case=fn.__name__, **allocations, arm=arm, cold_ms=cold, **measurements,
                                  **{operand_bytes: args[1].nbytes}, output_bytes=expected.nbytes,
                                  cuda_events=events, graphs=graphs, stats=stats)), flush=True)
        finally:
            backend.close()


def main():
    from reloc_torch.compiler import CompilerClient
    from reloc_torch.fx_import import import_graph

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(351)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x, ids = inputs()
        bias = torch.randn(ids.shape, dtype=torch.float16, device="cuda:0")
        compare(case, (x, ids), args.profile)
        compare(request, (x, ids, bias), args.profile)
        candidate, = import_graph(torch.fx.symbolic_trace(case), (x, ids)).candidates
        artifact = CompilerClient.from_environment().compile(candidate.recipe)
        print(json.dumps(diagnostics(artifact, x, ids)), flush=True)


if __name__ == "__main__":
    main()
