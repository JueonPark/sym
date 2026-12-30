"""Paired intact Inductor A/A and DETR controls. No placement selection."""
from random import Random
from statistics import median

from bench.issue401.detr import DETR, FX, SEPARATE, STACK
from bench.issue401.graph_study import REPEAT, ROUNDS, WARMUPS
from bench.issue401.placement import read
from bench.issue401.shadow_report import distribution


def paired_gains(reference, observed):
    """Bootstrap paired process medians. Blocks within a process share state."""
    if len(reference) != ROUNDS or len(observed) != ROUNDS:
        raise ValueError("expected one pair per process")
    gains = [100 * (a - b) / a for a, b in zip(reference, observed, strict=True)]
    rng = Random(430)
    bootstrap = sorted(median(rng.choices(gains, k=ROUNDS)) for _ in range(10000))
    return dict(process_pct=gains, median_pct=median(gains),
                ci95_pct=[bootstrap[249], bootstrap[9749]],
                faster_processes=sum(x > 0 for x in gains),
                absolute_ge_2pct=sum(abs(x) >= 2 for x in gains),
                absolute_ge_3pct=sum(abs(x) >= 3 for x in gains))


class Baseline(DETR):
    splits = ("validation",)
    staging_limit = 32 << 20
    execution = dict(DETR.execution, repeat=FX, staging_limit_bytes=staging_limit)
    counters = DETR.counters + ("transfer_resources",)

    def wires(self, name):
        wires = super().wires(name)
        return {**wires, REPEAT: wires[FX]}

    def verify_rewrite(self, name, path, after, stats):
        super().verify_rewrite(name, path, after, stats)
        resources = stats["transfer_resources"]
        # Both Sym controls issue one transfer per image, even when a
        # single FX region owns both writes to the final batch.
        calls = 1 + WARMUPS + self.samples
        retained = resources["retained_allocated_bytes"] + resources["retained_reserved_bytes"]
        if (resources["failures"] or resources["requests"] != 2 * calls
                or not 0 < retained <= resources["peak_live_staging_bytes"] <= self.staging_limit):
            raise ValueError(f"unexpected staging usage in {name} for {path}")

    def replay(self, directory):
        rounds = read(directory, "validation", cases=self.schedule)
        identity = rounds[0]["identity"]
        if identity["execution"] != self.execution:
            raise ValueError("changed baseline configuration")
        results = {}
        for name in self.schedule("validation"):
            cases = [r["cases"][name] for r in rounds]
            for case in cases:
                self.verify(name, case, None)
            results[name] = self.summarize(name, cases)
        return dict(identity=identity, cases=results)

    def summarize(self, name, cases):
        wires = self.wires(name)
        rows = {}
        for arm in (*wires, "eager"):
            stats = [distribution([block[arm] for block in case["samples"]]) for case in cases]
            row = dict(first_us=[c["first_us"][arm] for c in cases],
                       p50_us=[s["median"] for s in stats], p95_us=[s["p95"] for s in stats],
                       peak_cuda_bytes=[c["peak_cuda_bytes"][arm] for c in cases])
            if arm != FX:
                row["gain"] = paired_gains(rows[FX]["p50_us"], row["p50_us"])
            if arm not in (FX, REPEAT, "eager"):
                native = [c["graphs"][arm]["stats"] for c in cases]
                staged = arm in (SEPARATE, STACK)
                field = "staging_bytes" if staged else "direct_stack_payload_bytes"
                row.update(payload_bytes=native[0][field] // (1 + WARMUPS + self.samples),
                           payload_source="native_staging" if staged else "direct_stack",
                           native_executions=[n["native_executions"] for n in native],
                           fallbacks=[n["fallbacks"] for n in native])
                for key in ("requests", "retained_allocated_bytes", "retained_reserved_bytes",
                            "peak_live_staging_bytes"):
                    row[key] = [n["transfer_resources"][key] for n in native]
            else:
                row.update(payload_bytes=wires[FX], payload_source="input_geometry")
            rows[arm] = row
        return rows


STUDY = Baseline()

if __name__ == "__main__":
    STUDY.main("bench.issue430.baseline", __doc__)
