"""Local completed H2D dispatch pilot. Replay on CPU with the saved typed plan."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter_ns
from uuid import uuid4

import pyreloc
from reloc_torch.d2h_profile import digest
from .calibrate import target
from .protocol import ROUNDS, round_seed
from .shadow_report import distribution

CPU = "typed.v1/h2d/cpu_reference"
STAGED = "typed.v1/h2d/cpu_stages_cuda_stages@0"
FUSED = "typed.v1/h2d/cuda_dequant_relocate"
FORCED = (CPU, STAGED, FUSED)
FIT = ((128, 256), (2048, 512))
HELD = ((32, 256), (256, 256), (1024, 512), (4096, 512))
SAMPLES = 40
EXECUTION = dict(threads=8, scale=.5, pinning="pageable", buffers=2, streams=2,
                 stream="nondefault", staging="ephemeral", input="dense_cpu_s8",
                 output="fresh_cuda_f32", mode="inference", pipeline=True,
                 completion="blocking_synchronized", state="warm")


def check_sample(sample, expected, shape):
    n, k = shape
    wire = n*k*(4 if expected == CPU else 1)
    payload = wire + (0 if expected == CPU else 4*k)
    if (sample["id"], sample["wire"], sample["payload"]) != (expected, wire, payload):
        raise ValueError("unexpected implementation or traffic")
    if not 0 < sample["prepare_us"] < sample["total_us"] < math.inf:
        raise ValueError("invalid duration")


def compile_matrix():
    from reloc_torch.compiler import CompilerClient
    from reloc_torch.recipe import BindingParam, Dequantize, Recipe, TensorSpec, Transpose
    from reloc_torch.symbolic import Const, Symbol, dense_strides

    n, k = Symbol("s0"), Symbol("s1")

    def spec(shape, dtype):
        return TensorSpec(shape, dense_strides(shape), Const(0), dtype)

    scale = BindingParam("scale", "float32", (k,))
    recipe = Recipe(spec((n, k), "int8"),
                    (Dequantize("float32", scale, None, 1, "affine"), Transpose((1, 0))),
                    spec((k, n), "float32"), "h2d")
    return CompilerClient.from_environment().compile(recipe)


def measure(compiled, shape, rng, costs):
    import torch
    from reloc_torch.dispatch import prepare_typed_transfer, execute_typed_transfer

    src = torch.randint(-128, 128, shape, dtype=torch.int8,
                        generator=torch.Generator().manual_seed(rng.randrange(2**32)))
    params = {"scale": torch.full((shape[1],), EXECUTION["scale"])}
    expected = (src.float() * params["scale"]).t().contiguous().cuda()
    arms = {name: dict(implementation=name) for name in FORCED}
    if costs is not None:
        arms["auto"] = dict(completed=costs)
    names, previous, rounds = list(arms), None, []
    for _ in range(SAMPLES + 1):
        rng.shuffle(names)
        block = {}
        for name in names:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            req = prepare_typed_transfer(compiled, src, "cuda", parameters=params, **arms[name])
            prepared = perf_counter_ns()
            result = execute_typed_transfer(req, pinning=EXECUTION["pinning"])
            torch.cuda.synchronize()
            stop = perf_counter_ns()
            r, out = result.report, result.tensor
            if (not r["executed"] or r["id"] != req.selected["id"] or
                    r["policy"] != ("completed" if name == "auto" else "explicit") or
                    out.dtype != expected.dtype or out.stride() != expected.stride() or
                    not torch.equal(out, expected) or
                    (previous is not None and out.data_ptr() == previous.data_ptr())):
                raise RuntimeError("dispatch, value or ownership mismatch")
            previous = out
            block[name] = dict(id=r["id"], reason=r["placement_reason"], wire=r["wire_bytes"],
                               payload=r["payload_bytes_transferred"], total_us=(stop-start)/1000,
                               prepare_us=(prepared-start)/1000)
            check_sample(block[name], req.selected["id"] if name == "auto" else name, shape)
        rounds.append(block)
    return rounds


def worker(directory, split, index):
    import torch
    torch.set_num_threads(EXECUTION["threads"])
    seed = round_seed(split, index)
    rng = random.Random(seed)
    shapes = list(FIT if split == "fit" else FIT + HELD)
    rng.shuffle(shapes)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        compiled = compile_matrix()
        identity = dict(target=json.loads(json.dumps(target())), execution=EXECUTION, plan_hex=compiled.plan_bytes.hex(),
                        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        costs = fit(directory, identity)[0] if split == "test" else None
        cases = {key(shape): measure(compiled, shape, rng, costs) for shape in shapes}
    with (directory / f"{split}-{index}.json").open("x") as f:
        json.dump(dict(identity=identity, split=split, index=index, seed=seed,
                       round_id=uuid4().hex, cases=cases), f, allow_nan=False)


def key(shape):
    return "%dx%d" % shape


def read(directory, identity, split):
    rounds = []
    shapes = FIT if split == "fit" else FIT + HELD
    for index in range(ROUNDS):
        data = json.loads((directory / f"{split}-{index}.json").read_bytes())
        if (data["identity"] != identity or identity["execution"] != EXECUTION or
                data["split"] != split or data["index"] != index or
                data["seed"] != round_seed(split, index) or
                data["cases"].keys() != set(map(key, shapes))):
            raise ValueError("inconsistent machine, plan or split")
        rounds.append(data)
    if len({r["round_id"] for r in rounds}) != ROUNDS:
        raise ValueError("duplicate process")
    return rounds


def binding(identity, shape):
    plan = pyreloc.load_typed_plan(bytes.fromhex(identity["plan_hex"]))
    n, k = shape
    return pyreloc.bind_typed(plan, {"s0": n, "s1": k},
                              {"scale": ("float32", [k], struct.pack("<f", EXECUTION["scale"])*k)})


def validate(rounds, shape, decision=None):
    expected = {name: (name, "explicit_selection") for name in FORCED}
    if decision:
        expected["auto"] = decision["selected_id"], decision["reason"]
    for process in rounds:
        blocks = process["cases"][key(shape)]
        if len(blocks) != SAMPLES + 1 or any(b.keys() != expected.keys() for b in blocks):
            raise ValueError("incomplete paired samples")
        for block in blocks:
            for name, (row, reason) in expected.items():
                check_sample(block[name], row, shape)
                if block[name]["reason"] != reason:
                    raise ValueError("unexpected decision reason")
    return {name: [[b[name] for b in r["cases"][key(shape)]] for r in rounds] for name in expected}


def warm(samples, field="total_us", reduce=median):
    return [reduce([s[field] for s in process[1:]]) for process in samples]


def fit(directory, identity):
    rounds = read(directory, identity, "fit")
    machine, state = digest(identity["target"]), digest(EXECUTION)
    evidence = []
    for shape in FIT:
        ctx = pyreloc.typed_cost_context(binding(identity, shape), "h2d", "cuda",
                                         target=machine, state=state)
        samples = validate(rounds, shape)
        prefix = digest([rounds, shape]) + "/"
        for row in FORCED:
            times = warm(samples[row])
            delta = min(b-t for b, t in zip(warm(samples[CPU]), times, strict=True))
            evidence.append(pyreloc.CompletedCost(
                ctx, row, prefix+row, lower_us=min(times), median_us=median(times), upper_us=max(times),
                paired=None if row == CPU else (prefix+CPU, delta)))
    return pyreloc.TypedCosts(target=machine, state=state, evidence=evidence), rounds


def evaluate(samples, decision):
    def p95(times):
        return distribution(times)["p95"]

    totals = {arm: distribution(warm(rows)) for arm, rows in samples.items()}
    first = {arm: median(p[0]["total_us"] for p in rows) for arm, rows in samples.items()}
    best = min(FORCED, key=lambda arm: totals[arm]["median"])
    oracle = totals[best]["median"]
    actual = totals["auto"]["median"]
    selected = decision["selected_id"]
    saving = totals[CPU]["median"] - actual
    premium = first["auto"] - first[CPU]
    tails = {arm: warm(rows, reduce=p95) for arm, rows in samples.items()}
    excess = [a-b-max(10, .05*b) for a, b in zip(tails["auto"], tails[CPU], strict=True)]
    prepare = {arm: warm(rows, "prepare_us", p95) for arm, rows in samples.items()}
    overhead = [a-b for a, b in zip(prepare["auto"], prepare[CPU], strict=True)]
    return dict(decision=decision, warm_us=totals, first_us=first, best=best,
                p95_us={arm: distribution(times) for arm, times in tails.items()},
                upper_tail_excess_us=max(excess), prepare_p95_delta_us=distribution(overhead),
                break_even_calls=1+math.ceil(max(0, premium)/saving) if saving > 0 else None,
                loss_us=actual-oracle, regret_pct=100*(actual/oracle-1),
                path_regret_pct=100*(totals[selected]["median"]/oracle-1))


def replay(directory):
    identity = json.loads((directory / "fit-0.json").read_bytes())["identity"]
    costs, fit_rounds = fit(directory, identity)
    rounds = read(directory, identity, "test")
    if len({r["round_id"] for r in fit_rounds + rounds}) != 2*ROUNDS:
        raise ValueError("fit and test overlap")
    results = {}
    for shape in FIT + HELD:
        template = pyreloc.prepare_dispatch_template(binding(identity, shape), "h2d", "cuda",
                                                      completed=costs)
        if {r["id"] for r in template.capability["eligible"]} != set(FORCED):
            raise ValueError("incomplete forced comparison")
        decision = template.cost_decision
        samples = validate(rounds, shape, decision)
        results[key(shape)] = evaluate(samples, decision)
    held = [results[key(s)] for s in HELD]
    return dict(fit_sha256=digest(fit_rounds), test_sha256=digest(rounds), cases=results,
                held={k: distribution([r[k] for r in held])
                      for k in ("regret_pct", "path_regret_pct", "loss_us")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "replay"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", choices=("fit", "test"), help=argparse.SUPPRESS)
    parser.add_argument("--index", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "replay":
        print(json.dumps(replay(args.directory), sort_keys=True, indent=2, allow_nan=False))
    elif args.worker:
        worker(args.directory, args.worker, args.index)
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        for split in ("fit", "test"):
            for i in range(ROUNDS):
                print(split, i, flush=True)
                subprocess.run([sys.executable, "-m", "bench.issue401.typed_dispatch", "collect",
                                str(args.directory), "--worker", split, "--index", str(i)], check=True)


if __name__ == "__main__":
    main()
