"""Compare prepared H2D groups under identical scratch and reuse histories."""
from collections import Counter
from contextlib import nullcontext
import json
import math
import random
from statistics import median
import subprocess
from time import perf_counter_ns
from uuid import uuid4

from reloc_torch.d2h_profile import digest
from reloc_torch.placement import PlacementProfile, hardware
from .placement import CONTEXT, HELD, MATCHED, OPTIONS, SAMPLES, compare, main, read
from .protocol import ROUNDS, round_seed
from .shadow_report import distribution

CPU = "typed.v1/h2d/cpu_reference"
STAGED = "typed.v1/h2d/cpu_stages_cuda_stages@0"
FUSED = "typed.v1/h2d/cuda_relocate_f32"
ROWS = (CPU, STAGED, FUSED)
HISTORIES = ("reset", "grow", "reuse_cpu", "reuse_gpu")


def schedule(split):
    sizes = (MATCHED,) if split == "fit" else (MATCHED, *HELD)
    return {f"{history}-{n}": (history, n) for history in HISTORIES for n in sizes}


def catalog(n, history):
    # All runs use one transpose followed by FP32 -> FP16 cast.
    states = {"reset": ("cold", "cold", "cold"),
              "grow": ("growth", "growth", "growth"),
              "reuse_cpu": ("warm", "growth", "growth"),
              "reuse_gpu": ("growth", "cold", "warm")}[history]
    return {row: dict(id=row, path="sym_cpu" if row == CPU else "sym_gpu",
                      wire_bytes=n*256*width, device_bytes=n*256*scratch, state=state, exclusion=None)
            for row, state, width, scratch in zip(ROWS, states, (2, 4, 4), (0, 4, 8), strict=True)}


def validate(rows, n, history):
    if rows != catalog(n, history):
        raise ValueError(f"unexpected rows or capacity for {history} at {n}: {rows}")


def check_dispatch(observed, n, choice):
    counts = Counter({row: SAMPLES for row in ROWS})
    if choice:
        counts[choice] += SAMPLES
    payload = sum(v*n*256*(2 if k == CPU else 4) for k, v in counts.items())
    if observed != dict(dispatches={k.split("/")[-1]: v for k, v in counts.items()}, payload=payload):
        raise ValueError("unexpected timed dispatches or bytes")


def fit(rounds, target):
    profiles = {}
    prefix = digest(rounds)
    for name, (history, n) in schedule("fit").items():
        cases = [r["cases"][name] for r in rounds]
        for case in cases:
            validate(case["rows"], n, history)
            check_dispatch(case["observed"], n, None)
            if (case["family"] != cases[0]["family"] or len(case["samples"]) != SAMPLES or
                    any(b.keys() != set(ROWS) or not all(0 < x < math.inf for x in b.values())
                        for b in case["samples"])):
                raise ValueError("inconsistent fit data")
        observations = []
        for row, desc in cases[0]["rows"].items():
            times = [median(b[row] for b in c["samples"])/1000 for c in cases]
            observations.append(dict(family=cases[0]["family"], shape=[n, 256], strides=[256, 1],
                                     path=desc["path"], resource_state=desc["state"],
                                     wire_bytes=desc["wire_bytes"], implementation_id=row,
                                     evidence_id=f"{prefix}/{name}/{row}", context=CONTEXT,
                                     lower_ms=min(times), completed_ms=median(times), upper_ms=max(times)))
        profiles[history] = PlacementProfile(hardware=target, execution=rounds[0]["identity"]["execution"],
                                             observations=observations)
    return profiles


def replay(directory):
    training = read(directory, "fit", cases=schedule)
    tests = read(directory, "test", cases=schedule)
    if (training[0]["identity"] != tests[0]["identity"] or
            len({r["id"] for r in tests+training}) != 2*ROUNDS):
        raise ValueError("mixed or repeated process")
    profiles = fit(training, tests[0]["identity"]["target"])
    results, held = {}, []
    for name, (history, n) in schedule("test").items():
        cases = [r["cases"][name] for r in tests]
        if n == MATCHED and cases[0]["family"] != training[0]["cases"][name]["family"]:
            raise ValueError("matched control has different bindings")
        rows = catalog(n, history)
        def field(k):
            return {row: desc[k] for row, desc in rows.items()}
        decision = profiles[history]._select(cases[0]["family"], (n, 256), (256, 1), CONTEXT,
            field("state"), field("wire_bytes"), field("id"), {}, field("device_bytes"), CPU,
            paths=field("path"))
        winner = decision["selected_id"]
        for case in cases:
            validate(case["rows"], n, history)
            check_dispatch(case["observed"], n, winner)
            if case["family"] != cases[0]["family"] or case["decision"] != decision:
                raise ValueError("prepared decision mismatch")
        result = compare([c["samples"] for c in cases], winner, CPU, forced=ROWS)
        results[name] = dict(result, decision=decision)
        if n in HELD:
            held.append(result)
    return dict(cases=results, fit_sha256=digest(training), test_sha256=digest(tests),
                held={k: distribution([r[k] for r in held])
                      for k in ("loss_us", "regret_pct", "path_regret_pct", "placement_regret_pct")})


def measure(backend, run, intact, selector, resources, rng, src, history):
    import torch

    n = len(src)
    expected = src.t().contiguous().half().cuda()
    prime = None if history == "reset" else (FUSED if history == "reuse_gpu" else CPU)
    names = list(ROWS)
    if selector.profile:
        names.extend(["intact", "auto"])
    samples, previous, decision = [], None, None
    dispatches, payload = Counter(), 0
    for _ in range(SAMPLES):
        rng.shuffle(names)
        block = {}
        for name in names:
            # Clear and prime outside timing, identically for every arm.
            resources.clear()
            if prime:
                with selector.force(prime):
                    run(src[:16] if history == "grow" else src)
            before = backend.stats()
            fn = intact if name == "intact" else run
            with selector.force(name) if name in ROWS else nullcontext():
                torch.cuda.synchronize()
                start = perf_counter_ns()
                out = fn(src)
                torch.cuda.synchronize()
                block[name] = (perf_counter_ns()-start)/1000
            if (out.device != expected.device or out.dtype != expected.dtype or
                    out.stride() != expected.stride() or not torch.equal(out, expected)
                    or (previous is not None and out.data_ptr() == previous.data_ptr())):
                raise ValueError("incorrect output or storage reuse")
            previous = out
            if name == "intact":
                continue
            after = backend.stats()
            record = after["prepared_execution"]["last_decision"]
            rows = {r["id"]: r for r in record["rows"]}
            validate(rows, n, history)
            row = record["selected_id"]
            if (after["fallbacks"] or (name in ROWS and name != row) or
                    Counter(after["dispatches"])-Counter(before["dispatches"]) !=
                    {row.split("/")[-1]: 1}):
                raise ValueError("unexpected fallback or execution")
            dispatches[row.split("/")[-1]] += 1
            payload += after["typed_payload_bytes"]-before["typed_payload_bytes"]
            if name == "auto":
                if decision is not None and decision != record["cost_decision"]:
                    raise ValueError("unstable decision")
                decision = record["cost_decision"]
        samples.append(block)
    observed = dict(dispatches=dict(dispatches), payload=payload)
    check_dispatch(observed, n, decision and decision["selected_id"])
    return dict(samples=samples, rows=rows, observed=observed, decision=decision,
                family=record["family"]), record["execution"]


def worker(directory, split, index):
    import torch
    from reloc_torch import PreparedExecutionPolicy, PreparedPlacement, RelocBackend, TransferResources

    torch.set_num_threads(8)
    seed = round_seed(split, index)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    machine = hardware("cuda:0", require_locality=False)
    public = dict(machine)
    public["gpu_id_sha256"] = digest(public.pop("gpu_uuid"))
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    profiles = {}
    if split == "test":
        training = read(directory, "fit", cases=schedule)
        if training[0]["identity"]["target"] != public:
            raise ValueError("different calibration machine")
        profiles = fit(training, machine)

    def original(x):
        return x.t().contiguous().half().to("cuda:0")

    selector = PreparedPlacement(context=CONTEXT)
    policy = PreparedExecutionPolicy(min_bytes=0, min_reuses=0, row_policy=selector)
    tasks = list(schedule(split).items())
    rng.shuffle(tasks)
    cases, identity = {}, None
    with TransferResources() as resources, torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        backend = RelocBackend(prepared_execution=policy, transfer_resources=resources, transfer_options=OPTIONS)
        try:
            run = torch.compile(original, backend=backend, fullgraph=True, dynamic=True)
            intact = torch.compile(original, backend="eager", fullgraph=True, dynamic=True)
            sample = torch.randn(128, 256)
            intact(sample)
            for row in ROWS:
                with selector.force(row):
                    run(sample)
            for name, (history, n) in tasks:
                selector.profile = profiles.get(history)
                cases[name], execution = measure(backend, run, intact, selector, resources, rng,
                                                  torch.randn(n, 256), history)
                current = dict(target=public, execution=execution, revision=source)
                if ((identity and current != identity) or
                        (profiles and training[0]["identity"] != current)):
                    raise ValueError("changed settings or revision")
                identity = current
            if backend.stats()["plan_compiles"] != 1:
                raise ValueError("unexpected recompilation")
        finally:
            backend.close()
    with (directory / f"{split}-{index}.json").open("x") as f:
        json.dump(dict(identity=identity, split=split, index=index, seed=seed,
                       id=uuid4().hex, cases=cases), f, allow_nan=False)


if __name__ == "__main__":
    main(module="bench.issue401.prepared", collect=worker, analyze=replay, description=__doc__)
