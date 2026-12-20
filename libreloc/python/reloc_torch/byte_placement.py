"""Blocking D2H placement for a closed FP16 to saturated byte chain."""
from dataclasses import dataclass
import importlib.util
import operator

import torch

from .regions import Plan, transfer, value


@dataclass(frozen=True)
class DownloadPolicy:
    scratch: int = 1 << 30
    pinned: int = 0
    force: str | None = None

    def choose(self, count):
        # Relative byte costs. Charge CPU arithmetic, GPU arithmetic and
        # allocation separately. Ordinary .cpu() requires pageable output.
        rows = []
        for split, width, scratch, compute in (
            ("float16", 2, 0, 6), ("float32", 4, 4, 5), ("uint8", 1, 1, 1)
        ):
            reason = None
            if scratch * count > self.scratch:
                reason = "scratch_limit"
            elif split == "uint8" and not importlib.util.find_spec("triton"):
                reason = "triton_unavailable"
            elif self.pinned < 0:
                reason = "invalid_pinned_budget"
            rows.append(dict(split=split, bytes=width * count, scratch=scratch * count,
                             pinned=0, cost=count * (width + compute + .25 * scratch),
                             rejection=reason))
        choices = [r for r in rows if not r["rejection"]
                   and (self.force is None or self.force == r["split"])]
        return min(choices, key=lambda r: r["cost"], default=None), rows


def _method(n, name, nargs=1):
    return (isinstance(n, torch.fx.Node) and n.op == "call_method" and n.target == name
            and len(n.args) == nargs and not n.kwargs)


def byte_rule(policy):
    policy = policy or DownloadPolicy()

    def match(tail):
        down = transfer(tail, direction=("cuda", "cpu"))
        byte = down if down is not None else tail
        if not (_method(byte, "to", 2) and byte.args[1] is torch.uint8):
            return None
        rounding = byte.args[0]
        if not _method(rounding, "round"):
            return None
        mul = rounding.args[0]
        if not (isinstance(mul, torch.fx.Node) and mul.target in (operator.mul, "mul")
                and not mul.kwargs and len(mul.args) == 2):
            return None
        clamp, scale = mul.args
        if not (_method(clamp, "clamp", 3) and clamp.args[1:] == (0, 1)
                and type(scale) is int and 1 <= scale <= 255):
            return None
        widen = clamp.args[0]
        if not _method(widen, "float"):
            return None
        src = widen.args[0]
        members = [widen, clamp, mul, rounding, byte]
        if down is None:
            members.insert(0, src)
            src = transfer(src, direction=("cuda", "cpu"))
        else:
            members.append(tail)
        x = value(src)
        if not (isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.float16
                and x.is_contiguous() and type(x.numel()) is int and 0 < x.numel() < 2**31):
            return None
        chosen, rows = policy.choose(x.numel())
        if chosen is None:
            return None
        split = chosen["split"]

        def meta(t):
            return torch.empty_like(t, dtype=torch.uint8, device="cpu")

        def execute(t):
            if split == "uint8":
                from . import _rgb8
                with torch.cuda.device(t.device):
                    out = _rgb8.download(torch, t, scale=scale, pinned=False)
                return out, "selected_triton_pack", out.nbytes
            host = t.float().cpu() if split == "float32" else t.cpu()
            out = (host.float().clamp(0, 1) * scale).round().to(torch.uint8)
            return out, "host_pack_" + split, host.nbytes

        return Plan(str(dict(stages=["float", "clamp01", scale, "round_even", "uint8"],
                             chosen=split, candidates=rows)), tuple(members), (src,), meta, execute)
    return match
