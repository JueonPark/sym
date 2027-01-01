"""Inspect both compact wrappers, warm construction counts and CUDA API gaps."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns
from unittest.mock import patch

import pyreloc
import torch
from bench.issue333.padded_stack import pixels
from bench.issue428.extract import extract
from bench.issue430.activity import collect, pixel_cases
from bench.issue448.activity import compact_activity
from reloc_torch import transport
from .placement import COMPACT, LEGACY, Placement


class Profile(Placement):
    samples = 40


def inspect_calls(run, images, arm):
    """Instrument only after compilation, outside timing and Nsight."""
    from pyreloc import _pyreloc_torch

    counts, rows = Counter(), []
    stamps = {}

    def count(fn, key):
        def inner(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)
        return inner

    def probe(fn, key):
        def inner(*args, **kwargs):
            stamps[key] = perf_counter_ns()
            result = fn(*args, **kwargs)
            stamps[key + "_done"] = perf_counter_ns()
            return result
        return inner

    packet = torch.ops.reloc_torch.compact_stack
    cls = _pyreloc_torch.CompactPlacement if arm == COMPACT else pyreloc.PlacementLayout
    with ExitStack() as stack:
        for key in ("ConcreteDescriptor", "_storage_view"):
            stack.enter_context(patch.object(transport, key, count(getattr(transport, key), key)))
        stack.enter_context(patch.object(packet, "default", probe(packet.default, "op")))
        stack.enter_context(patch.object(cls, "execute", probe(cls.execute, "native")))
        for _ in range(40):
            stamps.clear()
            torch.cuda.synchronize()
            result = run(*images)
            torch.cuda.synchronize()
            del result
            rows.append([(stamps["native"]-stamps["op"])/1000,
                         (stamps["op_done"]-stamps["native_done"])/1000])
    if counts != (Counter(ConcreteDescriptor=40, _storage_view=120) if arm == LEGACY else Counter()):
        raise ValueError("unexpected warm descriptor or storage view construction")
    return dict(counts=counts, op_to_native_and_return_us=rows)


def wrappers(study, assets, output):
    from torch._inductor.utils import run_and_get_code

    output.mkdir(parents=True, exist_ok=True)
    report = {}
    torch.set_num_threads(study.execution["threads"])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        (_, batches), _ = study.load(assets)
        for index, batch in enumerate(batches):
            expected = pixels(*batch.images)
            hashes = set()
            for arm, tag in ((LEGACY, "legacy"), (COMPACT, "prepared")):
                torch._dynamo.reset()
                owner = study.backend(arm)
                try:
                    fn = torch.compile(pixels, backend=owner, fullgraph=True, dynamic=False)
                    result, (code,) = run_and_get_code(fn, *batch.images)
                    torch.testing.assert_close(result, expected, check_stride=True, rtol=0, atol=0)
                    if not torch.equal(result.view(torch.int32), expected.view(torch.int32)):
                        raise ValueError("wrapper changed pixel bits")
                    (output / f"{index}-{tag}.py").write_text(code)
                    launch, = [line for line in code.splitlines() if ".run(" in line]
                    if ("constant_pad_nd_stack" not in launch or ".copy_(" in code
                            or code.count(" = torch.ops.reloc_torch.compact_stack.default(") != 1
                            or code.count(" = empty_strided_cuda(") != 1):
                        raise ValueError("expected a compact upload and a single layout kernel")
                    kernel = code[code.index("def triton_"):code.index("async_compile.wait(")]
                    digest = hashlib.sha256((kernel + launch).encode()).hexdigest()
                    hashes.add(digest)
                    row = inspect_calls(fn, batch.images, arm)
                    if owner.stats()["runtime_executions"] != 41 or owner.stats()["fallbacks"]:
                        raise ValueError("unexpected number of native submissions")
                    report[f"{index}-{tag}"] = dict(row, kernel_sha256=digest)
                finally:
                    owner.close()
            if len(hashes) != 1:
                raise ValueError("B1 kernel source or launch changed")
    return report


def report(study, db):
    records = extract(db, prefix="430", details=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    starts = dict(db.execute("SELECT text, start FROM NVTX_EVENTS WHERE text LIKE '430:%'"))
    streams = dict(db.execute("SELECT start, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    ranges = list(db.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'placement.%'"))
    results = {}
    for name in pixel_cases(study):
        _, *shapes = study.schedule("validation")[name]
        arms = results[name] = {}
        for arm in study.wires(name):
            rows = arms[arm] = []
            for i in range(study.samples):
                tag = f"430:{name}:{arm}:{i}"
                record = records[tag]
                start = starts[tag]
                (_, kernel, _), = record["kernels"]
                summary = compact_activity(record, name, COMPACT if arm == LEGACY else arm,
                                           shapes, names, streams[start+kernel])
                calls = record["runtime"]
                wait = max(e for api, _, e in calls if api == "cudaStreamSynchronize")
                launch, = [s for api, s, _ in calls if api.startswith("cuLaunchKernel")]
                checks = {key: e-s for key, s, e in ranges
                          if start <= s <= e <= start+summary["before_copy_api_ns"]}
                if arm == COMPACT and set(checks) != {"placement.tensors", "placement.storage"}:
                    raise ValueError("expected native validation ranges before the first copy (enable NVTX)")
                rows.append(dict(summary, validation_ns=checks, runtime_ns=calls,
                                 wait_return_to_launch_ns=launch-wait))
        if len({r["kernel"] for a in (LEGACY, COMPACT) for r in arms[a]}) != 1:
            raise ValueError("unexpected layout kernel")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "report", "wrappers"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.path, study=Profile())
    elif args.command == "wrappers":
        if not args.output:
            parser.error("wrappers requires --output")
        print(json.dumps(wrappers(Profile(), args.path, args.output)))
    else:
        with sqlite3.connect(args.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            print(json.dumps(report(Profile(), db)))
