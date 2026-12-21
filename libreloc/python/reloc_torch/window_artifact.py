"""Admission and native host execution for static wire-v3 window regions."""
from dataclasses import dataclass
import hashlib
import json

from .artifact import _exact_keys, _integer, _validate_base


@dataclass(frozen=True)
class WindowArtifact:
    plan: bytes
    _metadata: str
    _program: object

    @property
    def manifest(self):
        return json.loads(self._metadata)

    @property
    def cache_key(self):
        # The manifest includes the compiler, source digest and full wire
        # digest (including result order, source slots and displacements).
        return hashlib.sha256(self._metadata.encode()).hexdigest()

    def execute(self, inputs, outputs):
        """Execute synchronously into disjoint dense host buffers in return order."""
        self._program.execute(inputs, outputs)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def admit_windows(mlir, plan, manifest):
    """Check both digests and cross-check metadata against the native decoder."""
    import pyreloc

    _exact_keys(manifest, ("schema_version", "wire_version", "compiler", "status",
                           "plan_count", "inputs", "results", "input_sha256", "plan_sha256"),
                "window manifest")
    _validate_base(manifest, (4, 3))
    if (manifest["status"] != "ok" or
            manifest["input_sha256"] != hashlib.sha256(mlir).hexdigest() or
            manifest["plan_sha256"] != hashlib.sha256(plan).hexdigest()):
        raise RuntimeError("window artifact digest or status mismatch")
    program = pyreloc.load_window_program(plan)
    # Strict JSON comparison distinguishes true/false from 1/0.
    if (_integer(manifest["plan_count"], "plan_count") != len(program.results) or
            _canonical(manifest["inputs"]) != _canonical(program.inputs) or
            _canonical(manifest["results"]) != _canonical(program.results)):
        raise RuntimeError("window manifest does not match decoded program")
    return WindowArtifact(plan, _canonical(manifest), program)
