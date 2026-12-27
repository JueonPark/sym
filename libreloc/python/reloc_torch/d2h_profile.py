"""Exact, completed-call observations for the blocking wire-v5 pilot."""
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median

import pyreloc

FORMAT = "sym.completed-placement/d2h-1"
ENDPOINT = "completed_graph"
BASELINE = "intact_fx"
STATES = ("cold", "warm")


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def current_target(device, compiler):
    import triton
    from .placement import hardware

    info = hardware(device, require_locality=False)
    info["gpu_id_sha256"] = digest(info.pop("gpu_uuid"))
    exporter = Path(compiler.executable)
    return dict(info, python=platform.python_version(), kernel=platform.release(),
                triton=triton.__version__, exporter_sha256=hashlib.sha256(exporter.read_bytes()).hexdigest())


def descriptors(program):
    """Pin row identity, transfer, staging and scratch to the native catalog."""
    n = program.elements
    rows = program.describe(triton=True, max_device_bytes=5*n, max_pinned_bytes=4*n)
    if any(r["reason"] for r in rows) or program.original_cut not in (0, 5):
        raise ValueError("the calibration pilot requires both providers and an endpoint cut")
    columns = ("implementation", "revision", "cut", "wire_dtype", "expected_bytes",
               "device_bytes", "pinned_bytes")
    result = {r["id"]: {k: r[k] for k in columns} for r in rows}
    result[BASELINE] = dict(expected_bytes=n if program.original_cut else 2*n)
    return result


def _validate(case, count):
    plan = pyreloc.load_d2h_plan(bytes.fromhex(case["plan_hex"]))
    strides = [math.prod(plan.shape[i+1:]) for i in range(len(plan.shape))]
    if (case["shape"] != plan.shape or case["strides"] != strides or
            case["scale"] != plan.scale or case["original_cut"] != plan.original_cut
            or not isinstance(case["graph"], str) or case["graph"] in ("", "unknown")):
        raise ValueError("invalid D2H case identity")
    expected = descriptors(plan)
    if case["rows"].keys() != expected.keys():
        raise ValueError("incomplete D2H row set")
    for name, row in case["rows"].items():
        if {k: v for k, v in row.items() if k not in STATES} != expected[name]:
            raise ValueError("incompatible D2H implementation")
        for state in STATES:
            times = row.get(state)
            if (not isinstance(times, list) or len(times) != count or
                    any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)):
                raise ValueError("invalid completed rounds")
    return (tuple(plan.shape), plan.scale, plan.original_cut, case["graph"])


class D2HProfile:
    """Own a snapshot. Each slot in a row's timing vector is one paired process."""

    def __init__(self, data):
        self._encoded = _encode(data)
        self.sha256 = hashlib.sha256(self._encoded).hexdigest()
        data = json.loads(self._encoded)
        if data["format"] != FORMAT or data["endpoint"] != ENDPOINT:
            raise ValueError("incompatible D2H profile")
        rounds = data["provenance"]["rounds"]
        if (not isinstance(rounds, list) or not 6 <= len(rounds) <= 128 or
                not all(isinstance(r, str) and r for r in rounds) or len(set(rounds)) != len(rounds)):
            raise ValueError("need at least six distinct paired rounds")
        if not all(isinstance(data[k], dict) and data[k] for k in ("target", "execution")):
            raise ValueError("missing target or execution identity")
        self._target = digest(data["target"])
        self._execution = digest(data["execution"])
        self._index = {}
        if not 1 <= len(data["cases"]) <= 256:
            raise ValueError("invalid D2H case count")
        for case in data["cases"]:
            key = _validate(case, len(rounds))
            if key in self._index:
                raise ValueError("duplicate D2H case")
            self._index[key] = case["rows"]

    @classmethod
    def build(cls, *, target, execution, provenance, cases):
        return cls(dict(format=FORMAT, endpoint=ENDPOINT, target=target,
                        execution=execution, provenance=provenance, cases=cases))

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(data)
        except (KeyError, TypeError, AttributeError, OverflowError, pyreloc.DecodeError) as exc:
            raise ValueError("malformed D2H profile") from exc

    def to_dict(self):
        return json.loads(self._encoded)

    def save(self, path):
        Path(path).write_bytes(self._encoded)

    @classmethod
    def load(cls, path, *, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("D2H profile checksum mismatch")
        return cls.from_dict(json.loads(raw))

    def lookup(self, program, *, graph, target, execution, state):
        """Return a native query and evidence. Unqualified contexts stay empty."""
        machine, options = digest(target), digest(execution)
        ctx = pyreloc.CostContext(program, graph=graph, endpoint=ENDPOINT, target=machine,
                                  state=digest([options, state]), fusion_known=graph not in ("", "unknown"))
        key = (tuple(program.shape), program.scale, program.original_cut, graph)
        rows = self._index.get(key)
        if not rows or state not in STATES or (machine, options) != (self._target, self._execution):
            return ctx, []

        prefix = digest([self.sha256, key, state]) + "/"
        baseline = rows[BASELINE][state]
        evidence = []
        for name, row in rows.items():
            times = row[state]
            # The process, rather than each repeated warm call, is the unit of
            # inference. At n >= 6, [min, max] covers the median at >= 96.875%.
            paired = None
            if name != BASELINE:
                paired = (prefix + BASELINE, min(b - t for b, t in zip(baseline, times, strict=True)))
            evidence.append(pyreloc.CompletedCost(
                ctx, name, prefix + name, lower_us=min(times), median_us=median(times),
                upper_us=max(times), paired=paired))
        return ctx, evidence
