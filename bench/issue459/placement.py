"""Paired blocking compact placement, with and without the native Torch bridge."""
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from bench.issue401.graph_study import FX, check_blocks
from bench.issue401.shadow_report import distribution
from bench.issue430.baseline import paired_gains
from bench.issue448.compact import Compact
from reloc_torch import RelocBackend, transport
from reloc_torch.stack_plans import COMPACT, KEEP

LEGACY = "compact_python"
ARMS = (FX, KEEP, LEGACY, COMPACT)


class Backend(RelocBackend):
    def __init__(self, arm, budget):
        super().__init__(compute_backend="inductor", stack_plan=KEEP if arm == KEEP else COMPACT,
                         stack_scratch_bytes=budget)
        self.arm = arm
        self.bind_us = []

    def __call__(self, gm, inputs):
        # Select at registration only. The two B1 wrappers call the same op
        # and use the same executor and completion contract throughout timing.
        prepare = transport.prepare_compact

        def bind(*args):
            if self.arm == LEGACY:
                return None
            start = perf_counter_ns()
            result = prepare(*args)
            self.bind_us.append((perf_counter_ns() - start)/1000)
            if result is None:
                raise RuntimeError("the prepared arm requires the CUDA Torch bridge")
            return result

        with patch.object(transport, "prepare_compact", bind):
            return super().__call__(gm, inputs)

    def stats(self):
        return dict(super().stats(), bind_us=self.bind_us)


class Placement(Compact):
    counters = Compact.counters + ("bind_us",)
    execution = {k: v for k, v in Compact.execution.items() if k != "repeat"}
    execution.update(plans=list(ARMS), submission="return_before_device_sync")

    def wires(self, name):
        return dict.fromkeys(ARMS, super().wires(name)[FX])

    def backend(self, path):
        return Backend(path, self.execution["stack_scratch_bytes"])

    @staticmethod
    def timer(call):
        import torch

        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        output = call()
        returned = perf_counter_ns()
        torch.cuda.synchronize()
        done = perf_counter_ns()
        return output, (done-start)/1e6, torch.cuda.max_memory_allocated()-baseline, (returned-start)/1000

    def verify_rewrite(self, name, path, after, stats):
        super().verify_rewrite(name, COMPACT if path == LEGACY else path, after, stats)
        if len(stats["bind_us"]) != int(path == COMPACT):
            raise ValueError("wrong native placement count")

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        check_blocks(case["submission_us"], False, self.wires(name), self.samples)
        for submit, done in zip(case["submission_us"], case["samples"], strict=True):
            if any(submit[arm] > done[arm] for arm in submit):
                raise ValueError("submission exceeded completion")

    def summarize(self, name, cases):
        rows = {}
        for arm in ARMS:
            row = rows[arm] = dict(first_us=[c["first_us"][arm] for c in cases],
                                   peak_cuda_bytes=[c["peak_cuda_bytes"][arm] for c in cases])
            for field, metric in (("samples", "complete"), ("submission_us", "submit")):
                values = [distribution([b[arm] for b in c[field]]) for c in cases]
                for key, label in (("median", "p50"), ("p95", "p95")):
                    row[f"{metric}_{label}"] = [d[key] for d in values]
        new = rows[COMPACT]
        for arm in ARMS[:-1]:
            rows[arm]["prepared_gain"] = {k: paired_gains(rows[arm][k], new[k])
                                          for k in new if k != "peak_cuda_bytes"}
        new["bind_us"] = [c["graphs"][COMPACT]["stats"]["bind_us"][0] for c in cases]
        saved = median(a - b for a, b in zip(rows[LEGACY]["complete_p50"], new["complete_p50"]))
        new["bind_payback_calls"] = median(new["bind_us"])/saved if saved > 0 else None
        return rows


if __name__ == "__main__":
    Placement().main("bench.issue459.placement", __doc__)
