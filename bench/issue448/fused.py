"""Compare intact A/A, delegated FX, compact Inductor and compact Triton."""
from bench.issue401.graph_study import FX, REPEAT, check_blocks
from bench.issue401.shadow_report import distribution
from bench.issue430.baseline import paired_gains
from bench.issue459.placement import Placement
from reloc_torch.stack_plans import COMPACT, FUSED, KEEP
from .compact import Compact


class Fused(Compact):
    execution = dict(Compact.execution, plans=[KEEP, COMPACT, FUSED], submission="return_before_device_sync")
    timer = staticmethod(Placement.timer)

    def backend(self, path):
        from reloc_torch.fast import _load_native_views

        if not hasattr(_load_native_views(), "CompactPlacement"):
            raise RuntimeError("the B1/B2 comparison requires the native CUDA Torch bridge")
        return super().backend(path)

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        check_blocks(case["submission_us"], False, self.wires(name), self.samples)
        for submit, done in zip(case["submission_us"], case["samples"], strict=True):
            if any(submit[arm] > done[arm] for arm in submit):
                raise ValueError("submission exceeded completion")

    def summarize(self, name, cases):
        rows = super().summarize(name, cases)
        for arm, row in rows.items():
            stats = [distribution([block[arm] for block in c["submission_us"]]) for c in cases]
            row.update(submit_p50_us=[s["median"] for s in stats], submit_p95_us=[s["p95"] for s in stats])
        for arm in (FX, REPEAT, KEEP, COMPACT):
            rows[arm]["b2_gain"] = {k: paired_gains(times, rows[FUSED][k])
                                    for k, times in rows[arm].items() if k.endswith("_us")}
        return rows


if __name__ == "__main__":
    Fused().main("bench.issue448.fused", __doc__)
