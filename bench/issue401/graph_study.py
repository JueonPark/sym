"""Collect and replay paired compiled graphs with an intact Inductor incumbent."""
import argparse
from contextlib import ExitStack, nullcontext
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from uuid import uuid4

import pyreloc
from reloc_torch.d2h_profile import digest
from .calibrate import target
from .placement import SAMPLES, read
from .protocol import ROUNDS, round_seed
from .shadow_report import distribution

FX = "intact_fx"
REPEAT = "intact_fx_repeat"
WARMUPS = 3


def arm_paths(paths, decision):
    # Give the A/A control its own torch.compile call and capture callback.
    arms = {k: FX if k == REPEAT else k for k in paths}
    if decision is not None:
        arms["auto"] = decision["selected_id"]
    return arms


def check_blocks(blocks, test, paths, samples=SAMPLES):
    keys = {*paths, "eager"}
    if test:
        keys.add("auto")
    if (len(blocks) != samples or any(b.keys() != keys or not all(
            0 < t < math.inf for t in b.values()) for b in blocks)):
        raise ValueError("invalid completed samples")


def compare(cases, selected, paths, samples=SAMPLES):
    if len(cases) != ROUNDS:
        raise ValueError("missing process")
    for c in cases:
        check_blocks(c["samples"], True, paths, samples)
        if not 0 < c["selection_us"] < math.inf:
            raise ValueError("invalid setup time")
    times, tails = {}, {}
    for arm in (*paths, "auto", "eager"):
        stats = [distribution([b[arm] for b in c["samples"]]) for c in cases]
        times[arm] = distribution([s["median"] for s in stats])
        tails[arm] = [s["p95"] for s in stats]
    best = min(paths, key=lambda k: times[k]["median"])
    actual, fastest = times["auto"]["median"], times[best]["median"]
    # One static decision before compilation. Show its cost over an explicit horizon.
    amortized = median(median(b["auto"] for b in c["samples"]) + c["selection_us"]/samples
                       for c in cases)
    excess = {k: max(a-b-max(10, .05*b) for a, b in zip(tails["auto"], tails[k], strict=True))
              for k in paths}
    return dict(times_us=times, best=best, loss_us=actual-fastest, regret_pct=100*(actual/fastest-1),
                path_regret_pct=100*(times[selected]["median"]/fastest-1),
                selection_us=distribution([c["selection_us"] for c in cases]),
                amortized_regret_pct=100*(amortized/fastest-1), upper_tail_excess_us=excess)


def measure(fn, args, paths, decision, selection_us, rng, *, dynamic, make_backend, counters,
            check, consumer=None, blocks=SAMPLES, trace_prefix=None, timer=None):
    import torch
    from bench.issue333.padded_stack import timed
    from reloc_torch import compat

    torch._dynamo.reset()
    paths = arm_paths(paths, decision)

    graphs, owners, runs = {}, {}, {"eager": fn}
    first, peaks, samples = {}, {}, []
    submissions = []
    with ExitStack() as stack:
        def compiler(arm, path):
            if path != FX:
                owners[arm] = make_backend(path)
                stack.callback(owners[arm].close)

            def capture(gm, inputs):
                if arm in graphs:
                    raise RuntimeError("unexpected recompilation")
                before = gm.code
                if path == FX:
                    graphs[arm] = dict(path=path, before=before, after=before, stats={})
                    return compat.compile_inductor(gm, inputs, {})
                result = owners[arm](gm, inputs)
                graphs[arm] = dict(path=path, before=before, after=result.rewritten.code)
                return result
            return capture

        for arm, path in paths.items():
            runs[arm] = torch.compile(fn, backend=compiler(arm, path), fullgraph=True, dynamic=dynamic)
        order = list(runs)
        for i in range(1 + WARMUPS + blocks):
            rng.shuffle(order)
            block, submitted = {}, {}
            for arm in order:
                if arm in owners:
                    owners[arm].stats()  # Retire the previous completed group.
                run = runs[arm]
                marker = (torch.cuda.nvtx.range(f"{trace_prefix}:{arm}:{i-WARMUPS-1}")
                          if trace_prefix and i > WARMUPS else nullcontext())
                with marker:
                    call = (lambda: run(*args)) if consumer is None else (lambda: consumer(run(*args)))
                    if timer is None:
                        out, ms, peak = timed(call)
                    else:
                        out, ms, peak, submitted[arm] = timer(call)
                check(arm, out)
                del out
                if i == 0:
                    first[arm] = 1000*ms
                elif i > WARMUPS:
                    peaks[arm] = max(peak, peaks.get(arm, 0))
                    block[arm] = 1000*ms
            if block:
                samples.append(block)
                if submitted:
                    submissions.append(submitted)
        for arm, owner in owners.items():
            stats = owner.stats()
            graphs[arm]["stats"] = {key: stats[key] for key in counters}
        case = dict(graphs=graphs, decision=decision, selection_us=selection_us, first_us=first,
                    peak_cuda_bytes=peaks, samples=samples)
        if submissions:
            case["submission_us"] = submissions
        return case


class Study:
    """Inputs, legal arms and execution checks are specific to each workload."""

    splits = ("fit", "test")
    samples = SAMPLES
    counters = ("dispatches", "typed_payload_bytes", "native_executions", "folded_executions",
                "fallbacks", "replaced_regions", "plan_compiles")

    def binding(self, name, identity):
        return pyreloc.PlacementBinding(digest([name, self.schedule("test")[name]]), digest(identity))

    def evidence_for(self, name, identity, prefix, medians):
        binding = self.binding(name, identity)
        wires = self.wires(name)
        return [pyreloc.CompletedCost(binding.context("warm", wires[row]), row, f"{prefix}/{name}/{row}",
                                     lower_us=min(times), median_us=median(times), upper_us=max(times))
                for row, times in medians.items()]

    def choose(self, name, identity, evidence):
        rows = [pyreloc.PlacementRow(row, "warm", wire) for row, wire in self.wires(name).items()]
        return self.binding(name, identity).select(FX, rows, evidence)

    def verify(self, name, case, decision):
        paths = arm_paths(self.wires(name), decision)
        check_blocks(case["samples"], decision is not None, paths, self.samples)
        if (case["decision"] != decision or case["graphs"].keys() != paths.keys()
                or (decision is None and case["selection_us"] != 0)):
            raise ValueError("wrong decision or compiled arms")
        original = case["graphs"][FX]["before"]
        if "reloc_torch" in original:
            raise ValueError("original graph contains a rewrite")
        for arm, path in paths.items():
            graph = case["graphs"][arm]
            if graph["path"] != path or graph["before"] != original:
                raise ValueError("wrong graph or row")
            if path != FX:
                self.verify_rewrite(name, path, graph["after"], graph["stats"])
            elif graph["stats"] or graph["after"] != original:
                raise ValueError("intact graph was modified")
        for k in ("first_us", "peak_cuda_bytes"):
            if case[k].keys() != case["samples"][0].keys() or not all(
                    0 < x < math.inf for x in case[k].values()):
                raise ValueError("invalid first call or allocation")

    def fit(self, rounds):
        identity = rounds[0]["identity"]
        if identity["execution"] != self.execution:
            raise ValueError("execution mismatch")
        prefix, evidence = digest(rounds), []
        for name in self.schedule("fit"):
            cases = [r["cases"][name] for r in rounds]
            for case in cases:
                self.verify(name, case, None)
            times = {row: [median(b[row] for b in c["samples"]) for c in cases] for row in self.wires(name)}
            evidence.extend(self.evidence_for(name, identity, prefix, times))
        return evidence

    def replay(self, directory):
        training, tests = [read(directory, split, cases=self.schedule) for split in ("fit", "test")]
        identity = training[0]["identity"]
        if tests[0]["identity"] != identity or len({r["id"] for r in training+tests}) != 2*ROUNDS:
            raise ValueError("mixed or repeated process")
        evidence = self.fit(training)
        results, held = {}, []
        for name in self.schedule("test"):
            decision = self.choose(name, identity, evidence)
            cases = [r["cases"][name] for r in tests]
            for case in cases:
                self.verify(name, case, decision)
            result = compare(cases, decision["selected_id"], self.wires(name), self.samples)
            for field in ("first_us", "peak_cuda_bytes"):
                result[field] = {k: distribution([c[field][k] for c in cases]) for k in cases[0][field]}
            results[name] = dict(result, decision=decision, payload_bytes=self.wires(name))
            if name not in self.schedule("fit"):
                held.append(result)
        return dict(cases=results, fit_sha256=digest(training), test_sha256=digest(tests),
                    held={k: distribution([r[k] for r in held])
                          for k in ("loss_us", "regret_pct", "path_regret_pct", "amortized_regret_pct")})

    def backend(self, path):
        from reloc_torch import RelocBackend
        return RelocBackend(compute_backend="inductor")

    def worker(self, directory, assets, split, index):
        import torch
        seed = round_seed(split, index)
        rng = random.Random(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(self.execution["threads"])
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            workload, provenance = self.load(assets)
            identity = dict(target=target(), execution=self.execution, inputs=provenance,
                            revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
            evidence = None
            if split == "test":
                training = read(directory, "fit", cases=self.schedule)
                if training[0]["identity"] != identity:
                    raise ValueError("changed target, inputs, revision or configuration")
                evidence = self.fit(training)
            tasks = list(self.schedule(split))
            rng.shuffle(tasks)
            cases = {}
            for name in tasks:
                decision, selection_us = None, 0
                if evidence is not None:
                    start = perf_counter_ns()
                    decision = self.choose(name, identity, evidence)
                    selection_us = (perf_counter_ns()-start)/1000
                cases[name] = self.run(name, workload, decision, selection_us, rng)
                self.verify(name, cases[name], decision)
        with (directory / f"{split}-{index}.json").open("x") as f:
            json.dump(dict(identity=identity, split=split, index=index, id=uuid4().hex, seed=seed,
                           cases=cases), f, allow_nan=False)

    def main(self, module, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("command", choices=("collect", "replay"))
        parser.add_argument("directory", type=Path)
        parser.add_argument("--assets", type=Path)
        parser.add_argument("--worker", choices=self.splits, help=argparse.SUPPRESS)
        parser.add_argument("--index", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
        args = parser.parse_args()
        if args.command == "replay":
            print(json.dumps(self.replay(args.directory), sort_keys=True, indent=2, allow_nan=False))
        elif not args.assets:
            parser.error("collect requires --assets")
        elif args.worker:
            self.worker(args.directory, args.assets, args.worker, args.index)
        else:
            args.directory.mkdir(parents=True, exist_ok=True)
            for split in self.splits:
                for i in range(ROUNDS):
                    print(split, i, flush=True)
                    subprocess.run([sys.executable, "-m", module, "collect", str(args.directory),
                                    "--assets", str(args.assets), "--worker", split, "--index", str(i)], check=True)
