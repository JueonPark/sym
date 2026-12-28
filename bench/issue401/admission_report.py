"""CPU replay for static admission. Check every decline and observed path."""
import argparse
import hashlib
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from reloc_torch.d2h_profile import BASELINE, D2HProfile, digest
from .analyze import aggregate, compare, fit
from .protocol import EXECUTION, ROUNDS, SAMPLES
from .shadow_report import distribution, extract

HELD = tuple(product(((3, 48, 80), (3, 512, 960)), (127, 255), (0, 5)))
MATCHED = (((3, 1088, 1920), 127, 0), ((3, 1088, 1920), 255, 0))
MODEL_SHAPES = ((3, 32, 32), (3, 512, 960), (3, 1088, 1920))
REQUESTS = 40


def check_action(arm, calls):
    d = arm["decision"]
    observed = d["observed"]
    keep = d["action"] == "keep_fx"
    if (arm["intact"] != keep or arm["handles"] != int(not keep)
            or arm["inductor"] != calls or arm["fallbacks"] or observed["fallbacks"]
            or observed["executions"] != arm["folded"] or arm["folded"] != (0 if keep else calls)
            or observed["row_id"] != d["selected_id"] or keep != (d["selected_id"] is None)
            or sum(observed["dispatches"].values()) != arm["folded"]
            or (observed["bytes"] == 0) != keep):
        raise ValueError("unexpected admission, replay or dispatch")
    if not keep:
        name = d["selected_id"]
        if (d["action"] != "choose" or observed["dispatches"] != {name.split(".")[0]: calls}
                or ("expected_bytes" in arm and observed["bytes"] != calls * arm["expected_bytes"])):
            raise ValueError("wrong implementation or transfer size")


def request_summary(rounds, incumbent=BASELINE):
    def p95(samples):
        if len(samples) != REQUESTS or any(x <= 0 or not math.isfinite(x) for x in samples):
            raise ValueError("invalid request samples")
        return sorted(samples)[math.ceil(.95*REQUESTS) - 1]

    baseline = [p95(r[incumbent]) for r in rounds]
    result = {}
    for arm in (BASELINE, "compat", "admit", "transparent"):
        times = [p95(r[arm]) for r in rounds]
        differences = [x-b for x, b in zip(times, baseline, strict=True)]
        excess = [d-max(10, .05*b) for d, b in zip(differences, baseline, strict=True)]
        result[arm] = dict(p95_us=distribution(times), delta_us=distribution(differences),
                           upper_excess_us=max(excess), within_margin=max(excess) <= 0)
    return result


def verify_decision(d, expected, profile, target, case):
    if (digest(d["proposal"]) != digest(expected) or
            d["selected_id"] != expected["selected_id"] or d["action"] != expected["action"] or
            d["reason"] != expected["reason"] or d["profile_sha256"] != profile.sha256 or
            d["state"] != "warm" or d["target"] != digest(target) or
            d["execution"] != digest(EXECUTION) or d["graph"] != case["graph"] or
            d["plan_sha256"] != hashlib.sha256(bytes.fromhex(case["plan_hex"])).hexdigest()):
        raise ValueError("prediction does not match the frozen inputs")
    if d["selected_id"]:
        chosen = case["rows"][d["selected_id"]]
        obs = d["observed"]
        if (obs["dispatches"] != {chosen["implementation"]: obs["executions"]} or
                obs["bytes"] != chosen["expected_bytes"] * obs["executions"]):
            raise ValueError("observation does not match the selected row")


def evaluate_case(profile, target, rounds):
    labels = {"full", "limited"}
    controls = []
    for case in rounds:
        if (not labels.issubset(case["arms"]) or
                any(sorted(order) != sorted(case["arms"]) for order in case["order"])):
            raise ValueError("missing paired arm")
        controls.append(dict(case, arms={k: v for k, v in case["arms"].items() if k not in labels},
                             order=[[k for k in order if k not in labels] for order in case["order"]]))
    case = aggregate(controls)
    medians = {k: median(row["warm"]) for k, row in case["rows"].items()}
    results = compare(profile, case, target, "warm")
    for row in results:
        label = row["policy"]
        arms = [r["arms"][label] for r in rounds]
        for arm in arms:
            check_action(arm, SAMPLES + 2)
            verify_decision(arm["decision"], row["decision"], profile, target, case)
            if (len(arm["warm_us"]) != SAMPLES or
                    any(x <= 0 or not math.isfinite(x) for x in
                        [arm["setup_us"], arm["first_us"], *arm["warm_us"]])):
                raise ValueError("invalid admission samples")
        warm = [median(arm["warm_us"]) for arm in arms]
        best = medians[row["best"]]
        selected = row["decision"]["selected_id"]
        saving = medians[BASELINE] - median(warm)
        cold = median(a["setup_us"]+a["first_us"] for a in arms)
        premium = cold - median(case["rows"][BASELINE]["cold"])
        row["actual"] = dict(warm_us=distribution(warm), cold_premium_us=premium,
            break_even_calls=1+math.ceil(max(0, premium)/saving) if saving > 0 else None,
            cold_us=distribution(a["setup_us"]+a["first_us"] for a in arms),
            loss_us=median(warm)-best, regret_pct=100*(median(warm)/best-1),
            path_regret_pct=(100*(median(warm)/medians[row["best_path"]]-1) if selected else None))
    return case, dict(shape=case["shape"], scale=case["scale"], original_cut=case["original_cut"],
                measured={k: distribution(v["warm"]) for k, v in case["rows"].items()},
                comparisons=results)


def quantile_bounds(samples):
    """One-sided 97.5% order statistics, conditional on IID requests."""
    xs = sorted(samples)
    n = len(xs)
    masses = [math.comb(n, k)*.95**k*.05**(n-k) for k in range(n+1)]
    lo = max(i for i in range(1, n+1) if sum(masses[:i]) <= .025)
    hi = min(i for i in range(1, n+1) if sum(masses[i:]) <= .025)
    return xs[lo-1], xs[hi-1]


def model_results(rounds, profile, keyed, cases):
    result = []
    for i, shape in enumerate(MODEL_SHAPES):
        rows = [r["requests"][i] for r in rounds]
        key = (shape, 255, 0)
        if key in keyed:
            control = cases[key]
            expected = keyed[key]["comparisons"][0]["decision"]
        else:
            data = profile.to_dict()
            control, = [case for case in data["cases"] if tuple(case["shape"]) == shape
                        and case["scale"] == 255 and case["original_cut"] == 0]
            expected = compare(profile, control, data["target"], "warm")[0]["decision"]
        names = {"admit", "transparent", BASELINE, "compat"}
        for row in rows:
            check_action(row["observation"], REQUESTS + 1)
            d = row["observation"]["decision"]
            if (tuple(row["shape"]) != shape or row["samples"].keys() != names or
                    len(row["order"]) != REQUESTS+1 or any(sorted(order) != sorted(names) for order in row["order"])
                    or row["output_sha256"] != rows[0]["output_sha256"]):
                raise ValueError("request protocol mismatch")
            verify_decision(d, expected, profile, profile.to_dict()["target"], control)
        samples = [r["samples"] for r in rows]
        bounds = {arm: quantile_bounds(x for r in samples for x in r[arm]) for arm in names}
        comparisons = {}
        for incumbent in (BASELINE, "compat"):
            summary = request_summary(samples, incumbent)
            lower = bounds[incumbent][0]
            for arm, stats in summary.items():
                stats["iid_delta_upper_us"] = bounds[arm][1]-lower
                stats["iid_margin_lower_us"] = max(10, .05*lower)
            comparisons[incumbent] = summary
        result.append(dict(shape=shape, action=expected["action"], reason=expected["reason"],
                           versus=comparisons))
    return result


def controls(directory, db):
    raw = json.loads((directory/"controls.json").read_text())
    traced = json.loads((directory/"trace.json").read_text())
    events = extract(db, traced)
    times = {}
    if traced.keys() != raw.keys() or len(raw) != 8:
        raise ValueError("missing positive control")
    for scale in (127, 255):
        expected = raw[f"retained_{scale}"]["output_sha256"]
        for mode, factor in (("retained", 2), ("triton", 1), ("staged", 4), ("transparent", 1)):
            key = f"{mode}_{scale}"
            for arm in (raw[key], traced[key]):
                if arm["output_sha256"] != expected or arm["expected_bytes"] != 65536*factor:
                    raise ValueError("control mismatch")
                if mode != "transparent":
                    check_action(arm, 2)
                    selected = dict(retained=None, triton="triton_pack.v1@5/pageable",
                                    staged="torch_stages.v1@4/pageable")
                    if arm["decision"]["selected_id"] != selected[mode]:
                        raise ValueError("unexpected dispatch")
            if mode in ("staged", "triton"):
                pairs = raw[key]["pairs"]
                if len(pairs) != 2000:
                    raise ValueError("incomplete paired guard samples")
                times[key] = distribution(r["admit"] - r["compat"] for r in pairs)
    return dict(events=events, incremental_us=times)


def evaluate(directory, profile, db):
    if fit(directory).sha256 != profile.sha256:
        raise ValueError("fit data disagree with the frozen profile")
    data = profile.to_dict()
    rounds = []
    seen = set(data["provenance"]["rounds"])
    groups = {k: [] for k in HELD + MATCHED}
    ids = set()
    for i in range(ROUNDS):
        r = json.loads((directory/f"admission-{i}.json").read_text())
        if (r["seed"] != 40800+i or r["index"] != i or r["profile_sha256"] != profile.sha256
                or r["target"] != data["target"] or r["execution"] != EXECUTION or r["round_id"] in seen
                or r["revision"] != data["provenance"]["source"] or len(r["requests"]) != len(MODEL_SHAPES)
                or (rounds and r["assets"] != rounds[0]["assets"])):
            raise ValueError("incompatible or repeated process")
        seen.add(r["round_id"])
        rounds.append(r)
        keys = set()
        observations = [row["observation"] for row in r["requests"]]
        for case in r["cases"]:
            key = (tuple(case["shape"]), case["scale"], case["original_cut"])
            if key not in groups or key in keys:
                raise ValueError("unexpected case")
            groups[key].append(case)
            keys.add(key)
            observations.extend(case["arms"][name] for name in ("full", "limited"))
        if keys != groups.keys():
            raise ValueError("incomplete round")
        for arm in observations:
            uid = arm["decision"]["decision_id"]
            if not uid or uid in ids:
                raise ValueError("repeated decision ID")
            ids.add(uid)

    cases, keyed = {}, {}
    for k, v in groups.items():
        cases[k], keyed[k] = evaluate_case(profile, data["target"], v)
    summaries = {}
    for label, keys in (("held", HELD), ("matched", MATCHED)):
        for policy in ("full", "limited"):
            comparisons = [c for key in keys for c in keyed[key]["comparisons"] if c["policy"] == policy]
            summaries[f"{label}/{policy}"] = dict(
                cases=len(keys), reasons=Counter(c["decision"]["reason"] for c in comparisons),
                coverage=sum(c["decision"]["baseline"]["status"] == "known" for c in comparisons),
                selected=sum(c["decision"]["action"] == "choose" for c in comparisons),
                actual_regret_pct=distribution(c["actual"]["regret_pct"] for c in comparisons),
                actual_loss_us=distribution(c["actual"]["loss_us"] for c in comparisons),
                heuristic_path_regret_pct=distribution(c["heuristic_path_regret_pct"] for c in comparisons))
    return dict(profile_sha256=profile.sha256, decisions=len(ids), summaries=summaries,
                cases=list(keyed.values()), requests=model_results(rounds, profile, keyed, cases),
                controls=controls(directory, db))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--sqlite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = D2HProfile.load(args.directory/"profile.json", sha256=args.sha256)
    path = args.sqlite or args.directory/"events.sqlite"
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        results = evaluate(args.directory, profile, db)
    finally:
        db.close()
    with args.output.open("x") as f:
        json.dump(results, f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
