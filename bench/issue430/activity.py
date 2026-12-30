"""Profile warmed DETR assembly separately from the paired latency study."""
import argparse
import json
from pathlib import Path
import random
import sqlite3

from bench.issue428.extract import extract
from .baseline import Baseline, FX


class Profile(Baseline):
    samples = 3


def activity(record, expected):
    copies = record["copies"]
    if any(kind != 1 for kind, *_ in copies):
        raise ValueError("unexpected transfer in DETR assembly")
    total = sum(copy[2] for copy in copies)
    if total != expected:
        raise ValueError(f"unexpected H2D payload {total}, expected {expected}")
    # The extractor sorts by GPU start. Concurrent streams can overlap.
    first = previous = end = copies[0][-2]
    active = 0
    for _, _, _, start, stop in copies:
        if not 0 <= previous <= start < stop <= record["wall_ns"]:
            raise ValueError("invalid or out-of-order H2D interval")
        previous = start
        active += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(h2d_bytes=total, copies=len(copies), active_ns=active,
                span_ns=end-first, kernels=len(record["kernels"]))


def pixel_cases(study):
    return [name for name in study.schedule("validation") if name.startswith("pixels/")]


def collect(assets):
    import torch

    study = Profile()
    torch.manual_seed(430)
    torch.set_num_threads(study.execution["threads"])
    rng = random.Random(430)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        workload, _ = study.load(assets)
        for name in pixel_cases(study):
            case = study.run(name, workload, None, 0, rng, trace=True)
            study.verify(name, case, None)


def report(records):
    study = Profile()
    ranges = records.copy()
    output = {}
    for name in pixel_cases(study):
        wires = study.wires(name)
        arms = output[name] = {}
        for arm, expected in (wires | {"eager": wires[FX]}).items():
            rows = arms[arm] = []
            for i in range(study.samples):
                tag = f"430:{name}:{arm}:{i}"
                if tag not in ranges:
                    raise ValueError(f"missing CUDA range {tag}")
                rows.append(activity(ranges.pop(tag), expected))
    if ranges:
        raise ValueError("unmatched CUDA ranges")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "extract", "report"))
    parser.add_argument("path", type=Path, help="COCO root, Nsight SQLite export or extracted JSON ranges")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.path)
    elif args.command == "extract":
        with sqlite3.connect(args.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            print(json.dumps(extract(db, prefix="430"), sort_keys=True))
    else:
        print(json.dumps(report(json.loads(args.path.read_text())), indent=2, sort_keys=True))
