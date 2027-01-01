"""Export paired measurements. Negative latency changes are faster."""
import argparse
import csv
from pathlib import Path
from statistics import median

from bench.issue401.placement import read
from bench.issue401.protocol import ROUNDS
from .placement import COMPACT, FX, KEEP, LEGACY, Placement

LABELS = {FX: "Inductor", KEEP: "Keep", LEGACY: "B1", COMPACT: "Prepared"}
METRICS = ("first_us", "submit_p50", "submit_p95", "complete_p50", "complete_p95")


def change(old, new):
    return round(100*(new-old)/old, 5)


def write(directory, name, rows):
    with (directory / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(source, output):
    study = Placement()
    report = study.replay(source)
    rounds = read(source, "validation", cases=study.schedule)
    blocks, pairs, comparisons = [], [], []
    for name, rows in report["cases"].items():
        task, index = name.split("/")
        case = dict(endpoint=task, pair=int(index)//2, memory="pinned" if int(index)%2 else "pageable")
        before, after = rows[LEGACY], rows[COMPACT]
        for i in range(ROUNDS):
            key = dict(case, process=i)
            pair = dict(key, bind_us=after["bind_us"][i])
            for metric in METRICS:
                a, b = before[metric][i], after[metric][i]
                pair[f"B1_{metric}"] = round(a, 4)
                pair[f"prepared_{metric}"] = round(b, 4)
                pair[f"{metric}_change_pct"] = change(a, b)
            for arm, label in LABELS.items():
                pair[f"{label}_peak_bytes"] = rows[arm]["peak_cuda_bytes"][i]
            pairs.append(pair)
            data = rounds[i]["cases"][name]
            for j, (submit, done) in enumerate(zip(data["submission_us"], data["samples"], strict=True)):
                row = dict(key, block=j, order="/".join(LABELS.get(arm, arm) for arm in submit))
                for metric, times in (("submit", submit), ("complete", done)):
                    for arm, label in LABELS.items():
                        row[f"{label}_{metric}_us"] = round(times[arm], 3)
                    row[f"{metric}_change_pct"] = change(times[LEGACY], times[COMPACT])
                blocks.append(row)
        for arm in (LEGACY, KEEP, FX):
            for metric in METRICS:
                gain = rows[arm]["prepared_gain"][metric]
                lo, hi = gain["ci95_pct"]
                comparisons.append(dict(case, reference=LABELS[arm], metric=metric,
                                        reference_us=round(median(rows[arm][metric]), 4),
                                        prepared_us=round(median(after[metric]), 4),
                                        change_pct=round(-gain["median_pct"], 5),
                                        low_pct=round(-hi, 5), high_pct=round(-lo, 5),
                                        faster_processes=gain["faster_processes"]))
    output.mkdir(parents=True, exist_ok=True)
    write(output, "samples.csv", blocks)
    write(output, "pairs.csv", pairs)
    write(output, "comparison.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
