"""Freeze a D2H fit profile, then evaluate saved validation rounds on CPU."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import pyreloc
from reloc_torch.d2h import D2HPolicy, choose
from reloc_torch.d2h_profile import BASELINE, D2HProfile, STATES, descriptors

from .protocol import EXECUTION, ROUNDS, SAMPLES, cases, round_seed


def _check_arm(name, row, arm):
    if any(arm[k] != value for k, value in row.items()):
        raise ValueError("stale or mislabeled implementation")
    if name != BASELINE and (arm["observed_bytes_per_call"] != row["expected_bytes"] or
                             arm["executions"] != SAMPLES + 2 or arm["fallbacks"] or
                             arm["dispatches"] != {row["implementation"]: SAMPLES + 2}):
        raise ValueError("unexpected dispatch or wire bytes")
    if not isinstance(arm["warm_us"], list) or len(arm["warm_us"]) != SAMPLES:
        raise ValueError("incomplete warm samples")
    times = [arm["setup_us"], arm["first_us"], *arm["warm_us"]]
    if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("invalid duration")


def aggregate(rounds):
    """Pair within process before comparing independent process medians."""
    fields = ("plan_hex", "shape", "strides", "scale", "original_cut", "graph")
    record = {k: rounds[0][k] for k in fields}
    program = pyreloc.load_d2h_plan(bytes.fromhex(record["plan_hex"]))
    if (record["shape"] != program.shape or record["scale"] != program.scale or
            record["original_cut"] != program.original_cut or
            record["strides"] != [math.prod(program.shape[i+1:]) for i in range(len(program.shape))]):
        raise ValueError("case metadata disagrees with the wire plan")
    catalog = descriptors(program)
    rows = {name: dict(row, cold=[], warm=[]) for name, row in catalog.items()}
    for case in rounds:
        if any(case[k] != record[k] for k in fields):
            raise ValueError("mixed graph or plan")
        if (case["arms"].keys() != rows.keys() or len(case["order"]) != SAMPLES + 1 or
                any(sorted(order) != sorted(rows) for order in case["order"])):
            raise ValueError("incomplete paired arms")
        for name, arm in case["arms"].items():
            _check_arm(name, catalog[name], arm)
            rows[name]["cold"].append(arm["setup_us"] + arm["first_us"])
            rows[name]["warm"].append(median(arm["warm_us"]))
    return dict(record, rows=rows)


def read_rounds(directory, split, *, reduce_case=aggregate):
    expected = list(cases(split))
    groups = {key: [] for key in expected}
    targets, revisions, ids, hashes = {}, set(), [], []
    for i in range(ROUNDS):
        raw = (directory / f"{split}-{i}.json").read_bytes()
        report = json.loads(raw)
        if (report["format"] != "sym.d2h-round/1" or report["execution"] != EXECUTION or
                report["index"] != i or report["split"] != split or
                report["seed"] != round_seed(split, i)):
            raise ValueError("wrong split or protocol")
        revisions.add(report["revision"])
        ids.append(report["round_id"])
        hashes.append(hashlib.sha256(raw).hexdigest())
        seen = set()
        for case in report["cases"]:
            threads = case["threads"]
            target = report["targets"][str(threads)]
            if target["torch_threads"] != threads or targets.setdefault(threads, target) != target:
                raise ValueError("inconsistent machine or software")
            key = (tuple(case["shape"]), case["scale"], case["original_cut"], threads)
            if key in seen or key not in groups:
                raise ValueError("unexpected case in split")
            seen.add(key)
            groups[key].append(case)
        if seen != groups.keys():
            raise ValueError("incomplete split")
    if len(revisions) != 1 or len(set(ids)) != ROUNDS:
        raise ValueError("mixed revisions or repeated round")
    provenance = dict(source=revisions.pop(), rounds=ids, sha256=hashes, split=split)
    return provenance, targets, [(key[-1], reduce_case(groups[key])) for key in expected]


def fit(directory):
    provenance, targets, records = read_rounds(directory, "fit")
    target, = targets.values()
    return D2HProfile.build(target=target, execution=EXECUTION, provenance=provenance,
                            cases=[case for _, case in records])


def compare(profile, case, target, state):
    program = pyreloc.load_d2h_plan(bytes.fromhex(case["plan_hex"]))
    context, evidence = profile.lookup(program, graph=case["graph"], target=target,
                                       execution=EXECUTION, state=state)
    times = {name: median(row[state]) for name, row in case["rows"].items()}
    results = []
    n = program.elements
    for label, policy in (("full", D2HPolicy(5*n, 4*n)),
                          ("limited", D2HPolicy(4*n, 0, allow_triton=False))):
        options = dict(triton=True, max_device_bytes=policy.max_device_bytes,
                       max_pinned_bytes=policy.max_pinned_bytes, allow_triton=policy.allow_triton)
        # Catalog eligibility precedes the additional profitability gate for pinning.
        rows = [r for r in program.describe(**options) if r["reason"] is None]
        eligible = [row["id"] for row in rows]
        pick, _ = choose(SimpleNamespace(program=program), policy, triton=True)
        heuristic, = [r["id"] for r in rows if all(r[k] == pick[k] for k in
                                                  ("cut", "implementation", "pinned_bytes"))]
        path = min(eligible, key=times.get)
        best = min([BASELINE, path], key=times.get)
        decision = pyreloc.select(program, context, evidence, **options)
        chosen = decision["selected_id"] or BASELINE
        results.append(dict(policy=label, eligible=eligible, heuristic=heuristic,
                            best_path=path, best=best, decision=decision,
                            loss_us=times[chosen] - times[best],
                            regret_pct=100 * (times[chosen] / times[best] - 1),
                            heuristic_path_regret_pct=100 * (times[heuristic] / times[path] - 1)))
    return results


def summarize(rows):
    def stats(key):
        values = sorted(row[key] for row in rows)
        return dict(median=median(values), p95=values[math.ceil(.95 * len(values)) - 1],
                    max=values[-1])

    return dict(cases=len(rows), baseline_coverage=sum(
                    r["decision"]["baseline"]["status"] == "known" for r in rows),
                reasons=Counter(r["decision"]["reason"] for r in rows),
                winners=Counter(r["best_path"] for r in rows),
                regret_pct=stats("regret_pct"), loss_us=stats("loss_us"),
                heuristic_path_regret_pct=stats("heuristic_path_regret_pct"))


def evaluate(directory, profile):
    data = profile.to_dict()
    validation, targets, records = read_rounds(directory, "validation")
    training = data["provenance"]
    if (training["source"] != validation["source"] or
            set(training["rounds"]) & set(validation["rounds"]) or
            any(t != dict(data["target"], torch_threads=k) for k, t in targets.items())):
        raise ValueError("validation must use independent rounds on the same build and machine")
    output = []
    for split, group in (("fit", [(data["target"]["torch_threads"], c) for c in data["cases"]]),
                         ("validation", records)):
        for threads, case in group:
            for state in STATES:
                report = compare(profile, case, targets[threads], state)
                summaries = {}
                for name, row in case["rows"].items():
                    xs = row[state]
                    summaries[name] = dict(lower_us=min(xs), median_us=median(xs), upper_us=max(xs))
                output.append(dict(split=split, threads=threads, state=state, shape=case["shape"],
                                   scale=case["scale"], original_cut=case["original_cut"],
                                   measured=summaries, comparisons=report))
    groups = {}
    for case in output:
        for row in case["comparisons"]:
            key = "/".join((case["split"], case["state"], row["policy"]))
            groups.setdefault(key, []).append(row)
    return dict(profile_sha256=profile.sha256, validation=validation, results=output,
                summaries={k: summarize(v) for k, v in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    profile = fit(args.directory)
    if args.action == "fit":
        profile.save(args.output)
        print(profile.sha256)
    else:
        if not args.profile or not args.sha256:
            parser.error("evaluation requires --profile and --sha256")
        frozen = D2HProfile.load(args.profile, sha256=args.sha256)
        if frozen.sha256 != profile.sha256:
            raise ValueError("fit data no longer match frozen profile")
        results = evaluate(args.directory, frozen)
        args.output.write_text(json.dumps(results, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
