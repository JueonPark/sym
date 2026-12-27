"""Verify the warmed Nsight copies against the separately timed decisions."""
import argparse
import json
from pathlib import Path
import sqlite3


def check_copies(db, arms):
    copies = {}
    for name, row in arms.items():
        ranges = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL",
                            (name,)).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"{name} expected one NVTX range, found {len(ranges)}")
        events = db.execute("""
            SELECT copyKind, bytes, streamId, end - start
            FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start >= ? AND end <= ?
        """, ranges[0]).fetchall()
        if len(events) != 1 or events[0][:2] != (2, row["expected_bytes"]):
            raise ValueError(f"{name} expected one {row['expected_bytes']}-byte D2H, found {events}")
        kind, size, stream, duration = events[0]
        copies[name] = dict(copyKind=kind, bytes=size, streamId=stream, duration_ns=duration)
    return copies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.measurements.read_text())
    copies = {}
    for case in report["sizes"]:
        height = case["shape"][1]
        base = args.directory / f"trace-{height}"
        trace = json.loads(base.with_suffix(".json").read_text())
        traced, = trace["sizes"]
        if (report["trace"] or not trace["trace"] or traced["shape"] != case["shape"]
                or traced["output_sha256"] != case["output_sha256"]
                or traced["arms"].keys() != case["arms"].keys()):
            raise ValueError(f"{height} mismatched trace")
        for name, arm in case["arms"].items():
            if arm.get("selected") != traced["arms"][name].get("selected"):
                raise ValueError(f"{height} {name} decision changed during tracing")
        db = sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            copies[height] = check_copies(db, case["arms"])
        finally:
            db.close()
    args.output.write_text(json.dumps(copies, indent=2) + "\n")


if __name__ == "__main__":
    main()
