"""Recompute timing, correctness, memory and GPU activity from the #435 Wiki package."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import median


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def comparison(arm, baseline):
    samples, ref = arm["ns"], baseline["ns"]
    if len(samples) != len(ref) or not samples or min(samples + ref) <= 0:
        raise ValueError("expected positive paired samples")
    clean = not any(x[k] for x in (arm, baseline) for k in ("labels", "logits"))
    return dict(p50_ns=median(samples), p95_ns=p95(samples), base_ns=median(ref), base95_ns=p95(ref),
                paired_wins=sum(a < b for a, b in zip(samples, ref)), rounds=len(ref),
                labels=arm["labels"], logits=arm["logits"], nonexact=arm["nonexact"],
                eligible=clean, win=clean and median(samples) < median(ref))


def repeatable(rows):
    return len(rows) == 3 and all(
        r["win"] and r["p50_ns"] <= .95 * r["base_ns"] and r["paired_wins"] > r["rounds"] / 2
        for r in rows)


def intervals(copies, wire, edge):
    uploads = [copy for copy in copies if copy[0] == 1]
    edge_ns = 0
    if edge and uploads and uploads[-1][2] == edge:
        *uploads, last = uploads
        edge_ns = last[-1] - last[-2]
    if sum(copy[2] for copy in uploads) != wire or bool(edge) != bool(edge_ns):
        raise ValueError("unexpected feature or edge upload")
    first = end = uploads[0][-2]
    active = 0
    for _, _, _, s, e in uploads:
        active += max(0, e - max(s, end))
        end = max(e, end)
    return dict(first_ns=first, active_ns=active, gaps_ns=end - first - active, edge_ns=edge_ns,
                chunks=len(uploads), d2h=sum(c[2] for c in copies if c[0] == 2))


def scores(row, name):
    arms = row["arms"]
    baseline = arms["inductor"]
    results = {key: comparison(rec, baseline) for key, rec in arms.items()}
    controls = [key for key, r in results.items()
                if key not in ("inductor", "auto") and r["eligible"]]
    best = min(controls, key=lambda key: results[key]["p50_ns"], default=None)
    for key, rec in arms.items():
        if key == "inductor":
            continue
        r = results[key]
        observed = rec["final"]
        last = observed["last"]
        if key == "auto":
            d = last["decision"]
            chosen = d["selected"]
            if (chosen["chunks"] != last["host_chunks"] or d["actual_copies"] != chosen["chunks"]
                    or chosen["retained_bytes"] != observed["retained"]
                    or len(rec["selection_ns"]) != r["rounds"]):
                raise ValueError("decision mismatch")
        if not observed["retained"] <= observed["high_water"] <= row["mib"] << 20:
            raise ValueError("invalid staging memory")
        yield dict(run=name, **{k: row[k] for k in ("task", "pin", "prepared", "mib", "threads", "batch", "wire")},
                   arm=key, **r, gain_pct=100 * (1 - r["p50_ns"] / r["base_ns"]),
                   base_nonexact=baseline["nonexact"], base_labels=baseline["labels"],
                   base_logits=baseline["logits"], eager_labels=row.get("eager", {}).get("labels"),
                   eager_logits=row.get("eager", {}).get("logits"),
                   setup_ns=rec["first_ns"], base_setup_ns=baseline["first_ns"],
                   selection_ns=median(rec["selection_ns"]) if rec["selection_ns"] else 0,
                   selection95_ns=p95(rec["selection_ns"]) if rec["selection_ns"] else 0,
                   copies=last["host_chunks"], buffers=last["host_buffers"], chunk_bytes=last["host_chunk_bytes"],
                   retained=observed["retained"], high_water=observed["high_water"], device_peak=rec["device_peak"],
                   reused=last.get("decision", {}).get("selected", {}).get("reused_buffers"),
                   best=best, regret_pct=100 * (r["p50_ns"] / results[best]["p50_ns"] - 1)
                   if best and r["eligible"] else None,
                   legacy_ns=results["legacy"]["p50_ns"] if "legacy" in results else None)


def profile(row, records):
    for arm, rec in row["arms"].items():
        samples = []
        for i in range(len(rec["ns"])):
            tag = f"435:{row['task']}:{row['batch']}:{arm}:{i}"
            trace = records.pop(tag)
            info = intervals(trace["copies"], row["wire"], row["edge"])
            if arm != "inductor" and info["chunks"] != rec["final"]["last"]["host_chunks"]:
                raise ValueError("profile count mismatch")
            samples.append(dict(**info, kernels=len(trace["kernels"]), wall_ns=trace["wall_ns"]))
        yield dict(task=row["task"], batch=row["batch"], pin=row["pin"], arm=arm,
                   **{k: median([s[k] for s in samples]) for k in samples[0]})


def read(path):
    with path.open() as src:
        args = json.loads(next(src))["args"]
        expected = set()
        for mib in args["budgets"]:
            default = list(map(str, range(20) if mib == 32 else (0, 1, 15, 18)))
            default.extend(f"{args['split']}-{n}" for n in (4, 1024, 16, 512, 32, 256, 64, 128))
            expected.update(product([mib], args["tasks"], args["pins"], args["prepared"],
                                    args["batches"] or default))
        for line in src:
            row = json.loads(line)
            key = tuple(row[k] for k in ("mib", "task", "pin", "prepared", "batch"))
            if key not in expected or row["threads"] != args["threads"]:
                raise ValueError("unexpected or duplicate case")
            expected.remove(key)
            if (set(row["arms"]) | set(row["skipped"]) != {"inductor", *args["arms"]}
                    or set(row["arms"]) & set(row["skipped"]) or "auto" not in row["arms"]):
                raise ValueError("incomplete arm coverage")
            if (len(row["order"]) != args["rounds"] or
                    any(len(a["ns"]) != args["rounds"] for a in row["arms"].values()) or
                    any(sorted(block) != sorted(row["arms"]) for block in row["order"])):
                raise ValueError("incomplete paired block")
            for name, arm in row["arms"].items():
                if name != "inductor" and arm["final"]["workers"] + 1 != args["threads"]:
                    raise ValueError("worker count mismatch")
            yield row
        if expected:
            raise ValueError("missing cases")


def write(path, rows):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(root, output):
    output.mkdir(exist_ok=True)
    timings, profiles, confirmations = [], [], defaultdict(list)
    for path in sorted(root.glob("*.jsonl")):
        name = path.stem
        if name.startswith("profile-"):
            records = json.loads(path.with_suffix(".json").read_text())
            for row in read(path):
                profiles.extend(profile(row, records))
            if records:
                raise ValueError("unmatched profile ranges")
            continue
        for row in read(path):
            for score in scores(row, name):
                timings.append(score)
                if name.startswith("confirm-"):
                    key = tuple(score[k] for k in ("task", "batch", "pin", "prepared", "mib", "threads", "arm"))
                    confirmations[key].append(score)
    write(output / "timings.csv", timings)
    if profiles:
        write(output / "profiles.csv", profiles)
    if confirmations:
        groups = []
        for key, rows in sorted(confirmations.items()):
            if len({r["run"] for r in rows}) != 3:
                raise ValueError("expected three independent confirm runs")
            groups.append(dict(zip(("task", "batch", "pin", "prepared", "mib", "threads", "arm"), key),
                               repeatable=repeatable(rows), faster_in_all=all(r["win"] for r in rows),
                               tail_in_margin=all(r["p95_ns"] <= r["base95_ns"] * 1.05 for r in rows),
                               **{k: median([r[k] for r in rows]) for k in
                                  ("p50_ns", "base_ns", "p95_ns", "base95_ns", "gain_pct", "selection_ns")}))
        write(output / "confirmed.csv", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.root, args.output)
