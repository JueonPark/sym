"""Replay held-out proposals and validate the paired dispatch and trace evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from reloc_torch.d2h_profile import D2HProfile, digest
from .analyze import _check_arm, aggregate, compare, fit, read_rounds, summarize
from .protocol import EXECUTION, cases
from .trace import check_copies

MODES = ("compat", "shadow")
POLICIES = ("full", "limited")
EXTRA = {f"{mode}_{label}" for mode in MODES for label in POLICIES}


def check_pair(a, b):
    decision = b["decision"]
    pick = decision["heuristic"]
    observed = decision["observed"]
    if ("decision" in a or not decision["decision_id"] or not a["rewrite"]
            or any(a[k] != b[k] for k in ("rewrite", "executions", "observed_bytes_per_call",
                                          "fallbacks", "dispatches"))
            or a.get("output_sha256") != b.get("output_sha256")
            or any(a[k] != b[k] or b[k] != pick[k] for k in ("implementation", "cut", "pinned_bytes"))
            or a["observed_bytes_per_call"] != pick["expected_bytes"] or a["fallbacks"]
            or a["dispatches"] != {pick["implementation"]: a["executions"]}
            or observed != dict(row_id=pick["id"], executions=a["executions"],
                                bytes=a["executions"] * pick["expected_bytes"],
                                dispatches=a["dispatches"], fallbacks={})):
        raise ValueError("rewrite or observed execution mismatch")


def check_kernels(a, b, size):
    if a["kernels"] != b["kernels"] or any(
            arm["copy"]["bytes"] != size or arm["copy"]["copyKind"] != 2 for arm in (a, b)):
        raise ValueError("kernel sequence or D2H copy changed")


def extract(db, trace):
    copies = check_copies(db, trace)
    result = {}
    for name, copy in copies.items():
        names = db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id
            JOIN NVTX_EVENTS n ON k.start>=n.start AND k.end<=n.end
            WHERE n.text=? ORDER BY k.start
        """, (name,)).fetchall()
        result[name] = dict(copy=copy, kernels=[x[0] for x in names])
    return result


def check_trace(directory, picks):
    trace = json.loads((directory / "trace.json").read_text())
    kernels = json.loads((directory / "kernels.json").read_text())
    summary = {}
    if (directory / "events.sqlite").exists():
        db = sqlite3.connect((directory / "events.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            if extract(db, trace) != kernels:
                raise ValueError("published events disagree with extracted kernel data")
        finally:
            db.close()
    if len(trace) != 4 * len(list(cases("test"))) + 2 or trace.keys() != kernels.keys():
        raise ValueError("unexpected trace set")
    schedule = [*cases("test"), ((3, 2160, 3840), 255, 0, 8)]
    for i, key in enumerate(schedule):
        for policy in (("cap96",) if i == len(schedule)-1 else POLICIES):
            left, right = [f"case{i}_{mode}_{policy}" for mode in MODES]
            a, b = trace[left], trace[right]
            check_pair(a, b)
            check_kernels(kernels[left], kernels[right], b["expected_bytes"])
            d = b["decision"]
            if any((tuple(t["shape"]), t["scale"], t["original_cut"], t["threads"]) != key or
                   t["executions"] != 2 or t["expected_bytes"] != t["observed_bytes_per_call"]
                   for t in (a, b)):
                raise ValueError("mislabeled trace")
            if policy == "cap96":
                if (d["heuristic"]["cut"] != 4 or d["profile_status"] != "missing" or
                        d["proposal"]["reason"] != "baseline_cost_unknown" or
                        d["proposal"]["action"] != "keep_fx" or b["expected_bytes"] != 99532800):
                    raise ValueError("unexpected 4K decision")
            elif d["observed"]["row_id"] != picks[i, policy]:
                raise ValueError("trace differs from timed run")
            count = len(kernels[right]["kernels"])
            if not count:
                raise ValueError("missing kernel trace")
            summary[right] = dict(kernels=count, bytes=b["expected_bytes"], row=d["observed"]["row_id"])
    return summary


def distribution(values):
    xs = sorted(values)
    if not all(math.isfinite(x) for x in xs):
        raise ValueError("invalid sample")
    return dict(min=xs[0], median=median(xs), max=xs[-1], p95=xs[math.ceil(.95 * len(xs)) - 1])


def forced(rounds):
    reduced = []
    for r in rounds:
        if (not EXTRA.issubset(r["arms"]) or
                any(sorted(order) != sorted(r["arms"]) for order in r["order"])):
            raise ValueError("missing paired shadow arm")
        reduced.append(dict(r, arms={k: v for k, v in r["arms"].items() if k not in EXTRA},
                            order=[[k for k in order if k not in EXTRA] for order in r["order"]]))
    return aggregate(reduced)


def check_prediction(d, result, case, target, profile, ids):
    expected = result["decision"]
    predicted = d["proposal"]
    # Strip only the extra descriptive fields attached to native estimates.
    rows = [{k: row[k] for k in ref} for row, ref in zip(predicted["rows"], expected["rows"], strict=True)]
    if (any(d[k] != case[k] for k in ("shape", "scale", "original_cut")) or
            digest(dict(predicted, rows=rows)) != digest(expected) or
            d["heuristic"]["id"] != result["heuristic"] or d["profile_sha256"] != profile.sha256 or
            d["profile_status"] != ("matched" if expected["baseline"]["status"] == "known" else "unmatched")
            or d["target"] != digest(target) or d["execution"] != digest([digest(EXECUTION), "warm"])
            or d["graph"] != case["graph"] or d["plan_sha256"] != hashlib.sha256(
                bytes.fromhex(case["plan_hex"])).hexdigest()
            or d["phase"] != "compile" or d["artifact_cache"] != "miss"
            or d["decision_cache"] != "disabled" or d["state"] != "warm" or d["decision_id"] in ids):
        raise ValueError("decision cannot be reproduced or ID was reused")
    ids.add(d["decision_id"])


def paired(rounds, result, case, target, profile, ids):
    label = result["policy"]
    data = {mode: dict(cold=[], warm=[]) for mode in MODES}
    desc = {k: v for k, v in case["rows"][result["heuristic"]].items()
            if k not in ("cold", "warm", "revision")}
    joined = []
    for r in rounds:
        pair = [r["arms"][f"{mode}_{label}"] for mode in MODES]
        check_pair(*pair)
        decision = pair[1]["decision"]
        check_prediction(decision, result, case, target, profile, ids)
        joined.append(decision["decision_id"])
        for mode, arm in zip(MODES, pair, strict=True):
            _check_arm(mode, desc, arm)
            data[mode]["cold"].append(arm["first_us"] + arm["setup_us"])
            data[mode]["warm"].append(median(arm["warm_us"]))
    times = {k: median(v["warm"]) for k, v in case["rows"].items()}
    path, best = times[result["best_path"]], times[result["best"]]
    result["heuristic_path_loss_us"] = times[result["heuristic"]] - path
    result["heuristic_loss_us"] = times[result["heuristic"]] - best
    result["heuristic_regret_pct"] = 100 * (times[result["heuristic"]] / best - 1)
    result["decision_ids"] = joined
    for mode in MODES:
        warm = median(data[mode]["warm"])
        result[mode] = dict(cold_us=distribution(data[mode]["cold"]), warm_us=distribution(data[mode]["warm"]),
                            loss_us=warm - best, regret_pct=100 * (warm / best - 1),
                            path_loss_us=warm - path, path_regret_pct=100 * (warm / path - 1))
    for state in ("warm", "cold"):
        result[f"paired_{state}_delta_us"] = distribution(
            b - a for a, b in zip(data["compat"][state], data["shadow"][state], strict=True))


def evaluate(directory, profile):
    if fit(directory).sha256 != profile.sha256:
        raise ValueError("changed fit data")
    test, targets, groups = read_rounds(directory, "test", reduce_case=lambda rows: rows)
    data = profile.to_dict()
    train = data["provenance"]
    if (test["source"] != train["source"] or set(test["rounds"]) & set(train["rounds"]) or
            any(t != dict(data["target"], torch_threads=n) for n, t in targets.items())):
        raise ValueError("incompatible test rounds")
    ids = set()
    control = json.loads((directory / "control.json").read_text())
    control_case = forced([control])
    for result in compare(profile, control_case, data["target"], "warm"):
        paired([control], result, control_case, data["target"], profile, ids)
        if result["decision"]["baseline"]["status"] != "known":
            raise ValueError("fit control missed")
    results, picks, summaries = [], {}, {}
    for i, (threads, rounds) in enumerate(groups):
        case = forced(rounds)
        costs = {name: distribution(row["warm"]) for name, row in case["rows"].items()}
        comparisons = compare(profile, case, targets[threads], "warm")
        for result in comparisons:
            paired(rounds, result, case, targets[threads], profile, ids)
            picks[i, result["policy"]] = result["heuristic"]
        results.append(dict(shape=case["shape"], scale=case["scale"], original_cut=case["original_cut"],
                            threads=threads, warm_us=costs, comparisons=comparisons))
    for label in POLICIES:
        rows = [r for case in results for r in case["comparisons"] if r["policy"] == label]
        summary = summaries[label] = summarize(rows)
        for key in ("heuristic_path_loss_us", "heuristic_loss_us", "heuristic_regret_pct"):
            summary[key] = distribution(r[key] for r in rows)
        for mode in MODES:
            summary[mode] = {k: distribution(r[mode][k] for r in rows)
                             for k in ("regret_pct", "loss_us", "path_loss_us", "path_regret_pct")}
        for state in ("cold", "warm"):
            k = f"paired_{state}_delta_us"
            summary[k] = distribution(r[k]["median"] for r in rows)
    batches = json.loads((directory / "overhead.json").read_text())
    if len(batches["single"]) != 2000 or len(batches["batched"]) != 200:
        raise ValueError("incomplete overhead study")
    return dict(profile_sha256=profile.sha256, test=test, results=results, summaries=summaries,
                joined=len(ids) - len(POLICIES), traces=check_trace(directory, picks),
                bookkeeping_us={label: distribution(b["shadow"] - b["compat"] for b in pairs)
                                for label, pairs in batches.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--sqlite", type=Path, help="extract warmed events into kernels.json first")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = D2HProfile.load(args.directory / "profile.json", sha256=args.sha256)
    if args.sqlite:
        db = sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            events = extract(db, json.loads((args.directory / "trace.json").read_text()))
        finally:
            db.close()
        with (args.directory / "kernels.json").open("x") as f:
            json.dump(events, f, sort_keys=True)
    results = evaluate(args.directory, profile)
    with args.output.open("x") as f:
        json.dump(results, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()
