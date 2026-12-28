"""Process-paired blocking placement study with an intact eager FX control."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from uuid import uuid4

from reloc_torch.d2h_profile import digest
from reloc_torch.placement import PlacementPolicy, PlacementProfile, hardware
from .protocol import ROUNDS, round_seed
from .shadow_report import distribution

SAMPLES = 40
CONTEXT = dict(cpu_load="idle", gpu_load="idle", overlap="none")
OPTIONS = dict(gather_threads=8, n_streams=1, n_buffers=2, pinning="pageable")
FAMILIES = (("h2d", False), ("h2d", True), ("d2h", True))
MATCHED, HELD = 512, (96, 2048)


def catalog(direction, typed, n):
    paths = ["torch_cpu", "torch_gpu", "sym_cpu"]
    paths = paths + ["sym_gpu"] if typed else ["native"] + paths
    ids = {p: f"placement.v1/{direction}/{p}" for p in paths}
    wires = {p: n*256*4 for p in paths}
    scratch = {}
    if typed:
        gpu = "cuda_relocate_f32" if direction == "h2d" else "cuda_stages_then_cpu@1"
        ids.update(sym_cpu=f"typed.v1/{direction}/cpu_reference", sym_gpu=f"typed.v1/{direction}/{gpu}")
        scratch["sym_gpu"] = n*256*(8 if direction == "h2d" else 2)
        for path in paths:
            if path.endswith("cpu" if direction == "h2d" else "gpu"):
                wires[path] //= 2
    return ids, wires, scratch


def check_dispatch(observed, direction, typed, n, choice, count):
    ids, wires, _ = catalog(direction, typed, n)
    dispatches, payload = {}, 0
    for path, row in ids.items():
        if row.startswith("typed.v1/"):
            calls = count*(1 + (choice == path))
            dispatches[row.split("/")[-1]] = calls
            payload += calls*wires[path]
    if observed != dict(dispatches=dispatches, payload=payload):
        raise ValueError("executed typed rows or payload mismatch")


def schedule(split):
    sizes = (MATCHED,) if split == "fit" else (MATCHED, *HELD)
    return {f"{d}-{'cast' if t else 'layout'}-{n}": (d, t, n)
            for d, t in FAMILIES for n in sizes}


def compare(processes, choice, incumbent, *, forced=None):
    """Count every automatic call, including conservative choices."""
    names = {"auto", "intact", "torch_cpu", "torch_gpu", "sym_cpu",
             "native" if incumbent == "native" else "sym_gpu"}
    if forced is not None:
        names = {"auto", "intact", *forced}
    if len(processes) != ROUNDS or any(len(p) != SAMPLES for p in processes):
        raise ValueError("incomplete processes")
    for process in processes:
        for block in process:
            if block.keys() != names or not all(0 < t < math.inf for t in block.values()):
                raise ValueError("incomplete or invalid block")
    times, tails = {}, {}
    for name in names:
        stats = [distribution([block[name] for block in p]) for p in processes]
        times[name] = distribution([s["median"] for s in stats])
        tails[name] = [s["p95"] for s in stats]
    oracle = min(sorted(names - {"auto", "intact"}), key=lambda k: times[k]["median"])
    best = min((oracle, "intact"), key=lambda k: times[k]["median"])
    actual, fastest = times["auto"]["median"], times[best]["median"]
    excess = {k: max(a-b-max(.05*b, 10) for a, b in zip(tails["auto"], tails[k], strict=True))
              for k in (incumbent, "intact")}
    return dict(times_us=times, best=best, best_placement=oracle, upper_tail_excess_us=excess,
                loss_us=actual-fastest, regret_pct=100*(actual/fastest-1),
                path_regret_pct=100*(times[choice]["median"]/fastest-1),
                placement_regret_pct=100*(actual/times[oracle]["median"]-1))


def read(directory, split, *, cases=schedule):
    rounds = []
    for i in range(ROUNDS):
        data = json.loads((directory / f"{split}-{i}.json").read_bytes())
        if (data["split"] != split or data["index"] != i or data["seed"] != round_seed(split, i)
                or data["cases"].keys() != cases(split).keys()
                or (i and data["identity"] != rounds[0]["identity"])):
            raise ValueError("mixed target, protocol or split")
        rounds.append(data)
    if len({r["id"] for r in rounds}) != ROUNDS:
        raise ValueError("duplicate process")
    return rounds


def fit(rounds, target):
    observations = []
    prefix = digest(rounds)
    for name, args in schedule("fit").items():
        ids, wires, _ = catalog(*args)
        cases = [r["cases"][name] for r in rounds]
        for case in cases:
            check_dispatch(case["observed"], *args, None, SAMPLES)
            if (len(case["samples"]) != SAMPLES or case["family"] != cases[0]["family"]
                    or any(b.keys() != ids.keys() or not all(0 < x < math.inf for x in b.values())
                           for b in case["samples"])):
                raise ValueError("inconsistent fit data")
        for path, row_id in ids.items():
            times = [median(b[path] for b in c["samples"])/1000 for c in cases]
            observations.append(dict(family=cases[0]["family"], shape=[MATCHED, 256], strides=[256, 1],
                                     path=path, resource_state="warm", wire_bytes=wires[path],
                                     context=CONTEXT, implementation_id=row_id,
                                     evidence_id=f"{prefix}/{name}/{path}", lower_ms=min(times),
                                     completed_ms=median(times), upper_ms=max(times)))
    return PlacementProfile(hardware=target, execution=rounds[0]["identity"]["execution"],
                            observations=observations)


def replay(directory):
    training, tests = read(directory, "fit"), read(directory, "test")
    if (training[0]["identity"] != tests[0]["identity"] or
            len({r["id"] for r in training+tests}) != 2*ROUNDS):
        raise ValueError("fit and test mismatch or overlap")
    profile = fit(training, tests[0]["identity"]["target"])
    results, held = {}, []
    for name, (direction, typed, n) in schedule("test").items():
        ids, wires, scratch = catalog(direction, typed, n)
        incumbent = "torch_cpu" if typed else "native"
        cases = [r["cases"][name] for r in tests]
        states = dict.fromkeys(ids, "warm")
        decision = profile._select(cases[0]["family"], (n, 256), (256, 1), CONTEXT,
                                   states, wires, ids, {}, scratch, incumbent)
        winner, = [p for p in ids if ids[p] == decision["selected_id"]]
        for case in cases:
            check_dispatch(case["observed"], direction, typed, n, winner, SAMPLES)
            if (case["decision"] != decision or case["choice"] != winner or
                    case["family"] != cases[0]["family"]):
                raise ValueError("automatic decision mismatch")
        result = compare([c["samples"] for c in cases], winner, incumbent)
        results[name] = dict(result, choice=winner, decision=decision)
        if n in HELD:
            held.append(result)
    return dict(cases=results, fit_sha256=digest(training), test_sha256=digest(tests),
                held={k: distribution([r[k] for r in held])
                      for k in ("loss_us", "regret_pct", "path_regret_pct", "placement_regret_pct")})


def measure(direction, typed, n, rng, profile):
    import torch
    from reloc_torch import RelocBackend, TransferResources
    from bench.issue227.placement import case

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    _, original, _, _ = case(direction, typed, False, device)
    src = torch.randn(n, 256, device="cpu" if direction == "h2d" else device)
    expected = original(src)
    ids, wires, _ = catalog(direction, typed, n)
    policy = PlacementPolicy(profile, context=CONTEXT, evaluator="shared")
    with TransferResources(max_typed_contexts=2, max_typed_contexts_per_device=2) as resources:
        backend = RelocBackend(placement=policy, transfer_resources=resources, transfer_options=OPTIONS)
        try:
            compiled = torch.compile(original, backend=backend, fullgraph=True, dynamic=True)
            intact = torch.compile(original, backend="eager", fullgraph=True, dynamic=True)
            names = list(ids)
            if profile:
                names.extend(["intact", "auto"])
            # Bring each provider to a successful call at the final capacity.
            for _ in range(3):
                for path in ids:
                    with policy.force(path):
                        compiled(src)
            intact(src)
            execution = backend.runtime.placement_configuration()[0]
            before = backend.stats()
            samples, previous, auto = [], None, None
            for _ in range(SAMPLES):
                rng.shuffle(names)
                block = {}
                for name in names:
                    run = intact if name == "intact" else compiled
                    with policy.force(name) if name in ids else nullcontext():
                        torch.cuda.synchronize()
                        start = perf_counter_ns()
                        out = run(src)
                        torch.cuda.synchronize()
                        block[name] = (perf_counter_ns()-start)/1000
                    if (out.stride() != expected.stride() or out.dtype != expected.dtype or
                            out.device != expected.device or not torch.equal(out, expected)
                            or (previous is not None and out.data_ptr() == previous.data_ptr())):
                        raise ValueError("output mismatch or live storage reuse")
                    previous = out
                    if name == "intact":
                        continue
                    record = policy.stats()["last"]
                    path = record["path"]
                    if (record["resource_state"] != "warm" or record["implementation_id"] != ids[path]
                            or record["wire_bytes"] != wires[path] or (name in ids and name != path)):
                        raise ValueError(f"unexpected placement {name} {path} {record['resource_state']}")
                    if name == "auto":
                        if auto and auto["cost_decision"] != record["cost_decision"]:
                            raise ValueError("unstable automatic decision")
                        auto = record
                samples.append(block)
            stats = backend.stats()
            if stats["fallbacks"] or stats["replaced_regions"] != 1:
                raise ValueError("missing placement or unexpected fallback")
            observed = dict(dispatches={k: v-before["dispatches"].get(k, 0)
                                         for k, v in stats["dispatches"].items()},
                            payload=stats["typed_payload_bytes"]-before["typed_payload_bytes"])
            check_dispatch(observed, direction, typed, n, auto and auto["path"], SAMPLES)
            result = dict(family=record["family"], samples=samples, observed=observed)
            if auto:
                result.update(choice=auto["path"], decision=auto["cost_decision"])
            return result, execution
        finally:
            backend.close()


def worker(directory, split, index):
    import torch
    seed = round_seed(split, index)
    rng = random.Random(seed)
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    machine = hardware("cuda:0", require_locality=False)
    public = dict(machine)
    public["gpu_id_sha256"] = digest(public.pop("gpu_uuid"))
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    profile = None
    if split == "test":
        training = read(directory, "fit")
        if training[0]["identity"]["target"] != public:
            raise ValueError("different calibration machine")
        profile = fit(training, machine)
    tasks = list(schedule(split).items())
    rng.shuffle(tasks)
    cases, identity = {}, None
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for name, args in tasks:
            cases[name], execution = measure(*args, rng, profile)
            current = dict(target=public, revision=source, execution=execution)
            if ((identity and identity != current) or
                    (profile and training[0]["identity"] != current)):
                raise ValueError("changed execution options or revision")
            identity = current
    with (directory / f"{split}-{index}.json").open("x") as f:
        json.dump(dict(identity=identity, split=split, index=index, seed=seed,
                       id=uuid4().hex, cases=cases), f, allow_nan=False)


def main(*, module="bench.issue401.placement", collect=worker, analyze=replay, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("command", choices=("collect", "replay"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", choices=("fit", "test"), help=argparse.SUPPRESS)
    parser.add_argument("--index", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "replay":
        print(json.dumps(analyze(args.directory), sort_keys=True, indent=2, allow_nan=False))
    elif args.worker:
        collect(args.directory, args.worker, args.index)
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        for split in ("fit", "test"):
            for i in range(ROUNDS):
                print(split, i, flush=True)
                subprocess.run([sys.executable, "-m", module, "collect",
                                str(args.directory), "--worker", split, "--index", str(i)], check=True)


if __name__ == "__main__":
    main()
