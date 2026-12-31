"""Measure intact Inductor through Sym after matching the padded stack."""
from statistics import median

from bench.issue401.detr import FX
from bench.issue401.graph_study import REPEAT, WARMUPS
from bench.issue401.shadow_report import distribution
from .baseline import paired_gains
from .search import DETECT, Search, describe

KEEP = "detr.v1/keep_fx"


def keep_stack(graph, inputs):
    from reloc_torch.fx_import import ImportReport, import_graph
    from reloc_torch.recipe import StackRecipe

    report = import_graph(graph, inputs)
    if len(report.candidates) != 1 or not isinstance(report.candidates[0].recipe, StackRecipe):
        raise ValueError("expected one eligible stack before declining the rewrite")
    # Decline the entire candidate, including both transfers, before FX mutation.
    return ImportReport((), report.exclusions)


class KeepFX(Search):
    modes = {}
    execution = dict(Search.execution, stack_h2d="keep_fx", staging_limit_bytes=None,
                     detector_pairs=[], assembly_pairs=list(DETECT))
    counters = ("inductor_compiles", "inductor_executions", "replaced_regions", "live_handles",
                "native_executions", "plan_compiles", "fallbacks")

    def schedule(self, split):
        return {name: pair for name, pair in super().schedule(split).items()
                if name.startswith("pixels/") and describe(name)["pair"] in DETECT}

    def wires(self, name):
        return dict.fromkeys((FX, REPEAT, KEEP), super().wires(name)[FX])

    def backend(self, path):
        from reloc_torch import RelocBackend

        if path != KEEP:
            raise ValueError("unexpected Sym path")
        return RelocBackend(compute_backend="inductor", importer=keep_stack)

    def verify_rewrite(self, name, path, after, stats):
        if (path != KEEP or stats["inductor_compiles"] != 1
                or stats["inductor_executions"] != 1 + WARMUPS + self.samples
                or any(stats[k] for k in self.counters if not k.startswith("inductor_"))):
            raise ValueError(f"unexpected delegation in {name}")

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        if case["graphs"][KEEP]["after"] != case["graphs"][FX]["before"]:
            raise ValueError("delegated graph was modified")

    def summarize(self, name, cases):
        rows = {}
        for arm in (*self.wires(name), "eager"):
            samples = [distribution([block[arm] for block in c["samples"]]) for c in cases]
            rows[arm] = dict(first_us=[c["first_us"][arm] for c in cases],
                             p50_us=[s["median"] for s in samples], p95_us=[s["p95"] for s in samples])
        for arm in (REPEAT, KEEP):
            rows[arm]["gain"] = paired_gains(rows[FX]["p50_us"], rows[arm]["p50_us"])
            rows[arm]["overhead_us"] = median(x-y for x, y in zip(
                rows[arm]["p50_us"], rows[FX]["p50_us"], strict=True))
        rows[KEEP]["gain_vs_repeat"] = paired_gains(rows[REPEAT]["p50_us"], rows[KEEP]["p50_us"])
        return dict(input=describe(name), arms=rows)


PROBE = KeepFX()

if __name__ == "__main__":
    PROBE.main("bench.issue430.keep_fx", __doc__)
