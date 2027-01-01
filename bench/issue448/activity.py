"""Inspect generated Inductor wrappers and warm CUDA activity outside timing."""
import argparse
import json
from pathlib import Path
import sqlite3

from bench.issue401.graph_study import FX
from bench.issue428.extract import extract
from bench.issue430.activity import activity, collect, pixel_cases, search_activity
from reloc_torch.stack_plans import COMPACT, FUSED
from .compact import Compact


class Profile(Compact):
    samples = 3


def wrappers(study, assets, output):
    import torch
    from torch._inductor.utils import run_and_get_code
    from bench.issue333.padded_stack import pixels

    output.mkdir(parents=True, exist_ok=True)
    arms = (FX, COMPACT, FUSED) if FUSED in study.execution["plans"] else (FX, COMPACT)
    storage = {}
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        (_, batches), _ = study.load(assets)
        for index, batch in enumerate(batches):
            expected = pixels(*batch.images)
            for arm in arms:
                owner = study.backend(arm) if arm != FX else None
                try:
                    fn = torch.compile(pixels, backend=owner or "inductor", fullgraph=True, dynamic=False)
                    result, (code,) = run_and_get_code(fn, *batch.images)
                    if not torch.equal(result.view(torch.int32), expected.view(torch.int32)):
                        raise ValueError("wrapper changed pixel bits")
                    tag = {FX: "a", COMPACT: "b1", FUSED: "b2"}[arm]
                    (output / f"{index}-{tag}.py").write_text(code)
                    if FUSED in arms:
                        del result
                        torch.cuda.synchronize()
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        batch_out = fn(*batch.images)
                        torch.cuda.synchronize()
                        peak = torch.cuda.max_memory_allocated() - baseline
                        live = torch.cuda.memory_allocated() - baseline
                        del batch_out
                        retained = torch.cuda.memory_allocated() - baseline
                        storage[f"{index}-{tag}"] = dict(compact_bytes=sum(x.nbytes for x in batch.images),
                                                        output_bytes=expected.nbytes, peak_bytes=peak,
                                                        output_live_bytes=live, retained_bytes=retained)
                    launches = [line for line in code.splitlines() if ".run(" in line]
                    if arm == FUSED:
                        if (launches or ".copy_(" in code or " = empty_strided_cuda(" in code
                                or code.count(" = torch.ops.reloc_torch.stack_transfer.default(") != 1):
                            raise ValueError(f"unexpected B2 wrapper in {index}")
                        continue
                    if (len(launches) != 1 or "constant_pad_nd_stack" not in launches[0]
                            or code.count(" = torch.ops.reloc_torch.compact_stack.default(") != int(bool(owner))
                            or code.count(".copy_(") != (0 if owner else 2)
                            or code.count(" = empty_strided_cuda(") != (1 if owner else 3)):
                        raise ValueError(f"unexpected Inductor wrapper in {index}-{tag}")
                finally:
                    if owner:
                        owner.close()
    if storage:
        (output / "storage.json").write_text(json.dumps(storage, sort_keys=True, indent=2))


def compact_activity(record, name, arm, shapes, names, kernel_stream):
    """Check both physical copies and separate the gaps around them."""
    sizes = [h*w*12 for h, w in shapes]
    summary = activity(record, sum(sizes))
    summary.update(search_activity(record, name, arm))
    kernels = [names[k] for k, *_ in record["kernels"]]
    calls = [start for api, start, _ in record["runtime"] if api == "cudaMemcpyAsync"]
    expected = "_compact_pad_stack" if arm == FUSED else "constant_pad_nd_stack"
    if (len(kernels) != 1 or expected not in kernels[0]
            or [c[2] for c in record["copies"]] != sizes or len(calls) != 2
            or record["copy_streams"] != [kernel_stream]*2 or record["fills"]
            or summary["event_syncs"] or summary["stream_syncs"] != (1 if arm in (COMPACT, FUSED) else 2)):
        raise ValueError(f"unexpected CUDA activity in {name} on {arm}")
    first, second = record["copies"]
    gap = second[-2] - first[-1]
    to_kernel = record["kernels"][0][-2] - second[-1]
    if min(gap, to_kernel) < 0:
        raise ValueError("expected serialized uploads and layout on the caller stream")
    return dict(summary, kernel=kernels[0], before_copy_api_ns=calls[0],
                copy_gap_ns=gap, to_kernel_ns=to_kernel)


def report(study, db):
    records = extract(db, prefix="430", details=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    starts = dict(db.execute("SELECT text, start FROM NVTX_EVENTS WHERE text LIKE '430:%'"))
    streams = dict(db.execute("SELECT start, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    results = {}
    for name in pixel_cases(study):
        _, *shapes = study.schedule("validation")[name]
        arms = results[name] = {}
        for arm in study.wires(name):
            rows = arms[arm] = []
            for i in range(study.samples):
                tag = f"430:{name}:{arm}:{i}"
                record = records[tag]
                (_, start, _), = record["kernels"]
                rows.append(compact_activity(record, name, arm, shapes, names, streams[starts[tag]+start]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "report", "wrappers"))
    parser.add_argument("path", type=Path, help="COCO root or Nsight SQLite export")
    parser.add_argument("--output", type=Path, help="directory for generated wrappers")
    parser.add_argument("--fused", action="store_true", help="include compact Triton in the comparison")
    args = parser.parse_args()
    if args.fused:
        from .fused import Fused
        study = Fused()
        study.samples = 3
    else:
        study = Profile()
    if args.command == "collect":
        collect(args.path, study=study)
    elif args.command == "wrappers":
        if not args.output:
            parser.error("wrappers requires --output")
        wrappers(study, args.path, args.output)
    else:
        with sqlite3.connect(args.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            print(json.dumps(report(study, db), sort_keys=True, indent=2))
