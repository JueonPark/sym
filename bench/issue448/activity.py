"""Inspect generated Inductor wrappers and warm CUDA activity outside timing."""
import argparse
import json
from pathlib import Path
import sqlite3

from bench.issue401.graph_study import FX
from bench.issue428.extract import extract
from bench.issue430.activity import activity, collect, pixel_cases, search_activity
from reloc_torch.stack_plans import COMPACT
from .compact import Compact


class Profile(Compact):
    samples = 3


def wrappers(study, assets, output):
    import torch
    from torch._inductor.utils import run_and_get_code
    from bench.issue333.padded_stack import pixels

    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        (_, batches), _ = study.load(assets)
        for index, batch in enumerate(batches):
            expected = pixels(*batch.images)
            for arm in (FX, COMPACT):
                owner = study.backend(arm) if arm == COMPACT else None
                try:
                    fn = torch.compile(pixels, backend=owner or "inductor", fullgraph=True, dynamic=False)
                    result, (code,) = run_and_get_code(fn, *batch.images)
                    if not torch.equal(result.view(torch.int32), expected.view(torch.int32)):
                        raise ValueError("wrapper changed pixel bits")
                    tag = "b1" if owner else "a"
                    (output / f"{index}-{tag}.py").write_text(code)
                    launches = [line for line in code.splitlines() if ".run(" in line]
                    if (len(launches) != 1 or "constant_pad_nd_stack" not in launches[0]
                            or code.count(" = torch.ops.reloc_torch.compact_stack.default(") != int(bool(owner))
                            or code.count(".copy_(") != (0 if owner else 2)
                            or code.count(" = empty_strided_cuda(") != (1 if owner else 3)):
                        raise ValueError(f"unexpected Inductor wrapper in {index}-{tag}")
                finally:
                    if owner:
                        owner.close()


def report(study, db):
    records = extract(db, prefix="430", details=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    results = {}
    for name in pixel_cases(study):
        _, *shapes = study.schedule("validation")[name]
        arms = results[name] = {}
        for arm, expected in study.wires(name).items():
            rows = arms[arm] = []
            for i in range(study.samples):
                record = records[f"430:{name}:{arm}:{i}"]
                summary = activity(record, expected)
                summary.update(search_activity(record, name, arm))
                kernels = [names[k] for k, *_ in record["kernels"]]
                if (len(kernels) != 1 or "constant_pad_nd_stack" not in kernels[0]
                        or [c[2] for c in record["copies"]] != [h*w*12 for h, w in shapes]
                        or len(set(record["copy_streams"])) != 1 or record["fills"]
                        or summary["event_syncs"] or summary["stream_syncs"] != (1 if arm == COMPACT else 2)):
                    raise ValueError(f"unexpected CUDA activity in {name} on {arm}")
                rows.append(dict(summary, kernel=kernels[0]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "report", "wrappers"))
    parser.add_argument("path", type=Path, help="COCO root or Nsight SQLite export")
    parser.add_argument("--output", type=Path, help="directory for generated wrappers")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.path, study=Profile())
    elif args.command == "wrappers":
        if not args.output:
            parser.error("wrappers requires --output")
        wrappers(Profile(), args.path, args.output)
    else:
        with sqlite3.connect(args.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            print(json.dumps(report(Profile(), db), sort_keys=True, indent=2))
