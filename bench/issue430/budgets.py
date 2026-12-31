"""Exercise native staging caps independently of timed DETR runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pyreloc

from bench.issue401.calibrate import target
from bench.issue401.detr import SEPARATE, STACK
from .search import STUDY, Search, describe

LIMITS = (4, 8, 9, 18, 32, 64)
CASES = tuple(name for name in STUDY.schedule("validation") if name.startswith("pixels/"))
ARMS = (SEPARATE, STACK, *STUDY.modes)


def check(name, arm, limit, row):
    """A failed native reservation is an exclusion. Never count it as a timed call."""
    staged = arm in (SEPARATE, STACK)
    if not 0 <= row["retained"] <= row["live"] <= limit << 20 or row["fallbacks"] or row["scratch"]:
        raise ValueError("resource accounting mismatch")
    size = describe(name)["output_bytes"]
    if row["status"] == "resource_limit":
        # The second image can be refused after the first has been staged.
        # Only the separate control completes a whole region at that point.
        partial = row["staging_bytes"] == size//2
        if (not staged or limit >= 32 or row["output_bytes"]
                or row["executions"] != int(partial and arm == SEPARATE)
                or row["staging_bytes"] not in (0, size//2) or bool(row["live"]) != partial):
            raise ValueError("unexpected staging rejection")
        return
    if (row["status"] != "ok" or row["output_bytes"] != size
            or row["executions"] != (2 if arm == SEPARATE else 1)
            or row["staging_bytes"] != (size if staged else 0)
            or bool(row["live"]) != staged):
        raise ValueError("unexpected budget probe execution")


def refused(error):
    # Separate transfers wrap native errors in transport and execution errors.
    while error.__cause__ is not None:
        error = error.__cause__
    return isinstance(error, pyreloc.TransferError) and str(error).startswith("resource_limit:")


def probe(study, arm, images, expected):
    import torch
    from bench.issue333.padded_stack import pixels

    torch._dynamo.reset()
    backend = study.backend(arm)
    try:
        run = torch.compile(pixels, backend=backend, dynamic=False, fullgraph=True)
        try:
            batch = run(*images)
        except (pyreloc.TransferError, RuntimeError) as error:
            if not refused(error):
                raise
            status, size = "resource_limit", 0
        else:
            torch.testing.assert_close(batch.view(torch.int32), expected.view(torch.int32),
                                       rtol=0, atol=0, check_stride=True)
            status, size = "ok", batch.nbytes
        torch.cuda.synchronize()
        stats = backend.stats()
        resources = stats["transfer_resources"]
        return dict(status=status, output_bytes=size, staging_bytes=stats["staging_bytes"],
                    live=resources["peak_live_staging_bytes"],
                    retained=resources["retained_allocated_bytes"] + resources["retained_reserved_bytes"],
                    scratch=resources["typed"]["peak_live_bytes"], fallbacks=stats["fallbacks"],
                    executions=stats["native_executions"])
    finally:
        backend.close()


def collect(assets):
    import torch
    from bench.issue333.padded_stack import pixels

    torch.set_num_threads(STUDY.execution["threads"])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        (_, batches), inputs = STUDY.load(assets)
        records = {}
        for name in CASES:
            print(name, file=sys.stderr, flush=True)
            images = batches[int(name.split("/")[1])].images
            expected = pixels(*images)
            records[name] = {}
            for limit in LIMITS:
                study = Search()
                study.staging_limit = limit << 20
                arms = records[name][str(limit)] = {}
                for arm in ARMS:
                    arms[arm] = probe(study, arm, images, expected)
                    check(name, arm, limit, arms[arm])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return dict(revision=revision, target=target(), inputs=inputs, records=records)


def replay(data, identity):
    if (data["target"] != identity["target"] or data["inputs"] != identity["inputs"]
            or data["records"].keys() != set(CASES)):
        raise ValueError("inconsistent budget study")
    counts = {}
    for name, records in data["records"].items():
        if records.keys() != set(map(str, LIMITS)):
            raise ValueError("missing budget")
        for key, arms in records.items():
            if arms.keys() != set(ARMS):
                raise ValueError("missing budget arm")
            totals = counts.setdefault(key, dict(direct=0, staged=0, excluded=0, partial=0))
            for arm, row in arms.items():
                check(name, arm, int(key), row)
                group = "staged" if arm in (STACK, SEPARATE) else "direct"
                totals["excluded" if row["status"] == "resource_limit" else group] += 1
                if row["status"] == "resource_limit" and row["staging_bytes"]:
                    totals["partial"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "replay"))
    parser.add_argument("path", type=Path, help="COCO directory or raw budget JSON")
    parser.add_argument("--summary", type=Path, help="paired search summary for replay")
    args = parser.parse_args()
    if args.command == "collect":
        result = collect(args.path)
    elif args.summary:
        result = replay(json.loads(args.path.read_bytes()), json.loads(args.summary.read_bytes())["identity"])
    else:
        parser.error("replay requires --summary")
    print(json.dumps(result, sort_keys=True, indent=2))
