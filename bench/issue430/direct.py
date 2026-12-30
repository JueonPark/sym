"""Paired DETR comparison with direct pitched H2D into a zeroed batch."""
from bench.issue401.detr import FX, STACK, WARMUPS
from .baseline import Baseline, paired_gains
from bench.issue401.graph_study import REPEAT

DIRECT = "detr.v1/direct_stack"


class Direct(Baseline):
    modes = {DIRECT: "direct"}
    execution = dict(Baseline.execution, stack_h2d="direct")
    counters = Baseline.counters + ("direct_stack_payload_bytes", "direct_stack_zero_bytes")

    def wires(self, name):
        wires = super().wires(name)
        return {**wires, **dict.fromkeys(self.modes, wires[FX])}

    def backend(self, path):
        if path in self.modes:
            return super().backend(STACK, stack_h2d=self.modes[path])
        return super().backend(path)

    def zero_bytes(self, name, path):
        return self.wires(name)[STACK]

    def verify_rewrite(self, name, path, after, stats):
        if path not in self.modes:
            return super().verify_rewrite(name, path, after, stats)
        self.verify_graph(name, STACK, after, stats)
        calls = 1 + WARMUPS + self.samples
        wires = self.wires(name)
        resources = stats["transfer_resources"]
        if (stats["staging_decisions"] or stats["staging_bytes"]
                or stats["direct_stack_payload_bytes"] != calls*wires[path]
                or stats["direct_stack_zero_bytes"] != calls*self.zero_bytes(name, path)
                or any(resources[k] for k in ("requests", "peak_live_staging_bytes",
                                               "retained_allocated_bytes", "retained_reserved_bytes"))):
            raise ValueError(f"unexpected direct stack counters for {name}")

    def summarize(self, name, cases):
        rows = super().summarize(name, cases)
        for path in self.modes:
            row = rows[path]
            row["gain_vs_repeat"] = paired_gains(rows[REPEAT]["p50_us"], row["p50_us"])
            row["zero_bytes"] = self.zero_bytes(name, path)
        return rows


STUDY = Direct()

if __name__ == "__main__":
    STUDY.main("bench.issue430.direct", __doc__)
