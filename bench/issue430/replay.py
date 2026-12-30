"""Rebuild the paired DETR reports and a flat results table without CUDA."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from bench.issue401.detr import PAIRS
from .activity import KeepProfile, SearchProfile, report
from .budgets import replay as budget_counts
from .keep_fx import PROBE
from .search import PAIR_LIST, STUDY


def verify_identity(search, probe):
    inputs = search["inputs"]
    hashes = inputs["image_sha256"]
    if (search["target"] != probe["target"] or inputs != probe["inputs"]
            or hashes.keys() != {str(i) for ids, *_ in PAIR_LIST for i in ids}
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())
            or inputs["pixels"] != [hashes[str(i)] for ids, *_ in PAIRS.values() for i in ids]):
        raise ValueError("inconsistent COCO inputs or target")


def table(summary, activity):
    for name, case in sorted(summary["cases"].items()):
        endpoint = name.split("/")[0]
        for arm, values in sorted(case["arms"].items()):
            gain = values.get("gain", {})
            low, high = gain.get("ci95_pct", ("", ""))
            row = dict(endpoint=endpoint, **case["input"], arm=arm,
                       first_us=median(values["first_us"]), p50_us=median(values["p50_us"]),
                       p95_us=median(values["p95_us"]), gain_pct=gain.get("median_pct", ""),
                       lower_pct=low, upper_pct=high, wins=gain.get("faster_processes", ""),
                       vs_repeat_pct=values.get("gain_vs_repeat", {}).get("median_pct", ""),
                       passes_2=2 in values["thresholds"] if "thresholds" in values else "",
                       passes_3=3 in values["thresholds"] if "thresholds" in values else "",
                       noninferior=values.get("noninferior", ""))
            for key in ("peak_cuda_bytes", "peak_live_staging_bytes", "retained_allocated_bytes",
                        "retained_reserved_bytes"):
                row[key] = median(values[key]) if key in values else ""
            # The separate profiler covers assembly only.
            trace = activity.get(name, {}).get(arm, [])
            for key in ("h2d_bytes", "copies", "active_ns", "span_ns", "before_h2d_ns", "pinned_bytes",
                        "zero_bytes", "fill_ns", "kernels", "kernel_ns", "stream_syncs", "event_syncs"):
                row[key] = median(sample[key] for sample in trace) if trace and key in trace[0] else ""
            yield row


def replay(data, output):
    def read(filename):
        return json.loads((data/filename).read_bytes())

    search = STUDY.replay(data/"runs")
    keep = PROBE.replay(data/"keep")
    verify_identity(search["identity"], keep["identity"])
    staging = read("probes.json")
    counts = budget_counts(staging, search["identity"])
    activity = report(read("ranges.json"), study=SearchProfile())
    delegation = report(read("keep-ranges.json"), study=KeepProfile())
    output.mkdir(parents=True, exist_ok=True)
    for name, result in (("summary", search), ("keep", keep), ("budgets", counts),
                         ("activity", activity), ("keep-activity", delegation)):
        with (output/f"{name}.json").open("x") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    for name, summary, traces in (("search", search, activity), ("keep", keep, delegation)):
        rows = list(table(summary, traces))
        with (output/f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.data, args.output)
