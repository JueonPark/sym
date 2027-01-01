"""Blocking compact DETR uploads against two intact compiles and delegated FX."""
from dataclasses import replace

from bench.issue401.detr import DETR, PAIRS
from bench.issue401.graph_study import FX, REPEAT, WARMUPS
from bench.issue401.shadow_report import distribution
from bench.issue430.baseline import Baseline, paired_gains
from reloc_torch.stack_plans import COMPACT, FUSED, KEEP


class Compact(Baseline):
    execution = dict(DETR.execution, pinning=["pageable", "pinned"], repeat=FX,
                     plans=[KEEP, COMPACT], stack_scratch_bytes=32 << 20)
    counters = ("inductor_compiles", "inductor_executions", "live_handles", "plan_compiles",
                "runtime_executions", "native_executions", "compact_stack_payload_bytes",
                "compact_stack_copy_calls", "async_h2d_bytes", "staging_decisions", "fallbacks")

    def schedule(self, split):
        # As in #444, even indices are pageable and odd indices are pinned.
        return {f"{endpoint}/{i}": PAIRS[i//2] for i in range(2*len(PAIRS))
                for endpoint in ("pixels", "request")}

    def load(self, assets):
        (model, original), provenance = super().load(assets)
        batches = []
        for batch in original:
            pinned = replace(batch, images=[x.pin_memory() for x in batch.images])
            if not all(x.is_pinned() for x in pinned.images):
                raise RuntimeError("expected pinned CPU images")
            batches.extend((batch, pinned))
        return (model, batches), provenance

    def wires(self, name):
        return dict.fromkeys((FX, REPEAT, *self.execution["plans"]), super().wires(name)[FX])

    def backend(self, path):
        from reloc_torch import RelocBackend

        return RelocBackend(compute_backend="inductor", stack_plan=path,
                            stack_scratch_bytes=self.execution["stack_scratch_bytes"])

    def verify_rewrite(self, name, path, after, stats):
        calls = 1 + WARMUPS + self.samples
        native = int(path in (COMPACT, FUSED))
        b1, b2 = int(path == COMPACT), int(path == FUSED)
        if (stats["inductor_compiles"] != 1 or stats["inductor_executions"] != calls
                or stats["live_handles"] != native or stats["plan_compiles"] != native
                or stats["runtime_executions"] != native*calls or stats["native_executions"] != native*calls
                or stats["compact_stack_payload_bytes"] != native*calls*self.wires(name)[path]
                or stats["compact_stack_copy_calls"] != 2*native*calls or stats["fallbacks"]
                or stats["staging_decisions"] or stats["async_h2d_bytes"]
                or after.count("reloc_torch.compact_stack.default") != b1
                or after.count("reloc_torch.stack_transfer.default") != b2
                or after.count("aten.as_strided.default") != 2*b1
                or after.count(".to(") != 2*(1-native)
                or after.count(".pad(") != 2*(1-b2) or after.count("torch.stack(") != 1-b2):
            raise ValueError(f"unexpected compact stack execution in {name} on {path}")

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        if case["graphs"][KEEP]["after"] != case["graphs"][FX]["before"]:
            raise ValueError("delegation changed the original graph")

    def summarize(self, name, cases):
        rows = {}
        for arm in self.wires(name):
            stats = [distribution([block[arm] for block in c["samples"]]) for c in cases]
            rows[arm] = dict(first_us=[c["first_us"][arm] for c in cases],
                             p50_us=[s["median"] for s in stats], p95_us=[s["p95"] for s in stats],
                             peak_cuda_bytes=[c["peak_cuda_bytes"][arm] for c in cases])
            if arm != FX:
                rows[arm]["gain"] = paired_gains(rows[FX]["p50_us"], rows[arm]["p50_us"])
        for control in (REPEAT, KEEP):
            rows[COMPACT]["gain_vs_" + control] = paired_gains(rows[control]["p50_us"], rows[COMPACT]["p50_us"])
        return rows


if __name__ == "__main__":
    Compact().main("bench.issue448.compact", __doc__)
