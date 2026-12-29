"""Paired, synchronized indexed H2D measurements for #435. Run as a module."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from bench.issue333.graphsage import lookup
from bench.issue401.graphsage import STUDY, TRACE
from reloc_torch import IndexedH2DPolicy, PreparedExecutionPolicy, RelocBackend, TransferResources

ARCHIVE = "0f60b04d9d78b0138a79c78344541472a4e3ce3dc2db9466c82fb772e87c3719"
SIZES = (4, 1024, 16, 512, 32, 256, 64, 128)
CONTROLS = ["legacy", "whole", "auto"] + [
    f"{mib}x{slots}" for mib in (1, 2, 4, 8) for slots in (1, 2)]


def policy(arm):
    if arm == "legacy":
        return None
    if arm in ("auto", "whole"):
        return IndexedH2DPolicy(arm)
    mib, slots = map(int, arm.split("x"))
    return IndexedH2DPolicy("fixed", mib << 20, buffers=slots)


def skip(arm, size, limit):
    if arm == "whole" and size > limit:
        return "live_limit"
    if "x" in arm:
        target, slots = map(int, arm.split("x"))
        chunk = (target << 20) // 200 * 200
        if chunk >= size:
            return "same_as_whole"
        if slots * chunk > limit:
            return "live_limit"
    return None


class Arm:
    def __init__(self, stack, fn, name, cfg):
        self.name = name
        self.cfg = cfg
        self.calls = self.copies = self.payload = self.compiles = 0
        self.rejected = 0
        self.limit = cfg["mib"] << 20
        backend = "inductor"
        if name != "inductor":
            self.owner = stack.enter_context(TransferResources(
                max_typed_retained_bytes=self.limit, max_typed_live_bytes=self.limit))
            prep = PreparedExecutionPolicy(min_bytes=0, min_reuses=0) if cfg["prepared"] else False
            self.sym = RelocBackend(
                compute_backend="inductor", transfer_resources=self.owner, indexed_h2d=policy(name),
                prepared_execution=prep, transfer_options=dict(
                    n_streams=1, pinning=cfg["pin"], gather_threads=cfg["threads"]))
            stack.callback(self.sym.close)
            backend = self.compile
        self.run = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)

    def compile(self, gm, inputs):
        compiled = self.sym(gm, inputs)
        code = compiled.rewritten.code
        full = self.cfg["task"] == "request"
        assert code.count("reloc_torch.index_select_transfer.default") == 1
        assert ("l_edges_.cuda()" in code) == (".index_add_(" in code) == full
        self.compiles += 1
        return compiled

    def snapshot(self, size):
        if self.name == "inductor":
            return {}
        stats = self.sym.stats()
        idx = stats["indexed_h2d"]
        last = idx["last"]
        memory = self.owner.stats()["typed"]
        self.calls += 1
        self.copies += last["host_chunks"]
        self.payload += size
        assert stats["native_executions"] == stats["typed_executions"] == idx["executions"] == self.calls
        assert stats["dispatches"] == {"cpu_reference": self.calls} and not stats["fallbacks"]
        assert stats["typed_payload_bytes"] == self.payload
        assert memory["copy_calls"] == self.copies == idx["chunks"]
        assert memory["retained_bytes"] <= memory["peak_live_bytes"] <= self.limit
        if self.cfg["prepared"]:
            assert stats["prepared_execution"]["index_bindings"] == self.calls + self.rejected
        if self.name == "auto":
            d = last["decision"]
            p = d["selected"]
            assert d["actual_copies"] == p["chunks"] == last["host_chunks"]
            assert p["buffers"] == last["host_buffers"]
            assert p["chunk_bytes"] == last["host_chunk_bytes"]
            assert p["retained_bytes"] == d["retained_bytes"] == memory["retained_bytes"]
            assert p["peak_live_bytes"] == d["peak_live_bytes"] <= self.limit
            assert p[self.cfg["pin"] + "_bytes"] > 0
        return dict(last=last, retained=memory["retained_bytes"], high_water=memory["peak_live_bytes"],
                    allocations=memory["host_allocations"], workers=memory["background_workers"])


def timed(arm, args, tag):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if tag:
        torch.cuda.nvtx.range_push(tag)
    start = perf_counter_ns()
    out = arm.run(*args)
    torch.cuda.synchronize()
    elapsed = perf_counter_ns() - start
    if tag:
        torch.cuda.nvtx.range_pop()
    return out, elapsed, torch.cuda.max_memory_allocated() - before


def check(out, ref, record, full):
    if not full:
        assert out.stride() == ref.stride() and torch.equal(out.view(torch.int16), ref.view(torch.int16))
        return
    assert out.stride() == ref.stride() and out.dtype == ref.dtype
    # FP32 index_add_ reductions can vary even on repeated intact calls.
    # Keep every violation, including the baseline's own repeat variability.
    if not torch.equal(out, ref):
        record["nonexact"] += 1
        record["logits"] += int((~torch.isclose(out, ref, rtol=.003, atol=.003)).sum())
        record["labels"] += int((out.argmax(1) != ref.argmax(1)).sum())


def measure(cfg, fn, cases, rng, args):
    torch._dynamo.reset()
    with ExitStack() as stack:
        arms = {name: Arm(stack, fn, name, cfg) for name in ["inductor", *args.arms]}
        for label, inputs in cases:
            size = inputs[1].numel() * 200
            result = dict(**cfg, batch=label, wire=size, edge=inputs[2].nbytes if len(inputs) > 2 else 0,
                          arms={}, skipped={}, order=[])
            eager = fn(*inputs)
            active = []
            for name, arm in arms.items():
                reason = skip(name, size, arm.limit)
                if reason:
                    result["skipped"][name] = reason
                    continue
                try:
                    first, setup, _ = timed(arm, inputs, None)
                except RuntimeError as error:
                    if "live-byte limit" not in str(error) or name == "auto":
                        raise
                    # Binding precedes scratch admission. A rejected control
                    # must not increment the completed transfer or copy count.
                    arm.rejected += 1
                    assert arm.owner.stats()["typed"]["copy_calls"] == arm.copies
                    assert arm.sym.stats()["native_executions"] == arm.calls
                    result["skipped"][name] = "live_limit_at_execution"
                    continue
                if name == "inductor":
                    ref = first
                    if len(inputs) == 2:
                        assert torch.equal(ref.view(torch.int16), eager.view(torch.int16))
                        assert ref.stride() == eager.stride()
                    else:
                        result["eager"] = dict(
                            logits=int((~torch.isclose(ref, eager, rtol=.003, atol=.003)).sum()),
                            labels=int((ref.argmax(1) != eager.argmax(1)).sum()))
                rec = dict(first_ns=setup, first=arm.snapshot(size), ns=[], selection_ns=[], device_peak=0)
                rec.update(nonexact=0, logits=0, labels=0)
                check(first, ref, rec, len(inputs) > 2)
                result["arms"][name] = rec
                for _ in range(args.warmup):
                    timed(arm, inputs, None)
                    arm.snapshot(size)
                active.append(name)
            graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            for i in range(args.rounds):
                rng.shuffle(active)
                result["order"].append(active.copy())
                for name in active:
                    arm, rec = arms[name], result["arms"][name]
                    tag = f"435:{cfg['task']}:{label}:{name}:{i}" if args.profile else None
                    out, ns, peak = timed(arm, inputs, tag)
                    rec["ns"].append(ns)
                    rec["device_peak"] = max(rec["device_peak"], peak)
                    snap = arm.snapshot(size)
                    if name == "auto":
                        rec["selection_ns"].append(snap["last"]["decision"]["decision_ns"])
                    rec["final"] = snap
                    check(out, ref, rec, len(inputs) > 2)
            assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs
            yield result


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch._dynamo.config.recompile_limit = 64
    rng = random.Random(args.seed)
    (model, x, trace), meta = STUDY.load(args.archive)
    assert meta["artifact_sha256"] == ARCHIVE
    data = {str(i): b for i, b in enumerate(trace)}
    data.update(torch.load(args.fresh, map_location="cpu", weights_only=True)["trace"])

    def request(features, ids, edges, seeds):
        return model(lookup(features, ids), edges.cuda(), seeds)

    with args.output.open("x") as stream:
        def save(row):
            print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)

        save(dict(args=vars(args) | dict(archive=ARCHIVE, fresh=sha256(args.fresh.read_bytes()).hexdigest(),
                                        output=args.output.name), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))
        for mib in args.budgets:
            labels = args.batches or [*map(str, range(20) if mib == 32 else TRACE),
                                      *(f"{args.split}-{s}" for s in SIZES)]
            for task in args.tasks:
                cases = []
                for label in labels:
                    b = data[label]
                    values = (x, b["node_ids"])
                    if task == "request":
                        values += (b["edges"], b["seeds"])
                    cases.append((label, values))
                for prepared in args.prepared:
                    for pin in args.pins:
                        cfg = dict(task=task, prepared=bool(prepared), pin=pin, mib=mib, threads=args.threads)
                        print(cfg, flush=True)
                        for row in measure(cfg, lookup if task == "lookup" else request, cases, rng, args):
                            save(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+")
    parser.add_argument("--split", choices=["explore", "confirm"], default="explore")
    parser.add_argument("--budgets", type=int, nargs="+", default=[32, 64, 4, 8, 9, 18])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", default=["lookup", "request"])
    parser.add_argument("--pins", nargs="+", default=["pinned", "pageable"])
    parser.add_argument("--prepared", type=int, nargs="+", default=[1, 0])
    parser.add_argument("--arms", nargs="+", default=CONTROLS)
    parser.add_argument("--seed", type=int, default=435)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main(parser.parse_args())
