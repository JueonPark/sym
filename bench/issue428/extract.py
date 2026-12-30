"""Extract CUDA activity from a single-process Nsight Systems SQLite export."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sqlite3


def extract(db, *, prefix="435", details=False):
    ranges = list(db.execute(
        "SELECT start, end, text FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY start", (prefix + ":%",)))
    starts = [s for s, _, _ in ranges]
    if not starts or any(end > start for (_, end, _), start in zip(ranges, starts[1:])):
        raise ValueError("expected sequential measured ranges")
    result = {tag: dict(wall_ns=e - s, copies=[], kernels=[]) for s, e, tag in ranges}
    if len(result) != len(ranges):
        raise ValueError("expected a unique label for each measured range")
    refs = {}
    for s, e, cid in db.execute("SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
        i = bisect_right(starts, s) - 1
        if i >= 0 and s < ranges[i][1]:
            start, end, tag = ranges[i]
            assert e <= end and cid not in refs
            refs[cid] = tag, start
    tables = [
        ("copies", "MEMCPY", "copyKind, srcKind, bytes" + (", streamId" if details else "")),
        ("kernels", "KERNEL", "shortName"),
    ]
    if details:
        for row in result.values():
            row.update(fills=[], copy_streams=[], runtime=[])
        tables.append(("fills", "MEMSET", "value, bytes, streamId"))
        for s, e, cid, name in db.execute(
                "SELECT start, end, correlationId, value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "JOIN StringIds ON nameId = id ORDER BY start"):
            if cid in refs:
                tag, start = refs[cid]
                result[tag]["runtime"].append([name.split("_v")[0], s - start, e - start])
    for field, table, columns in tables:
        for s, e, cid, *values in db.execute(
                f"SELECT start, end, correlationId, {columns} FROM CUPTI_ACTIVITY_KIND_{table} ORDER BY start"):
            if cid in refs:
                tag, start = refs[cid]
                if details and field == "copies":
                    result[tag]["copy_streams"].append(values.pop())
                result[tag][field].append([*values, s - start, e - start])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(extract(db), sort_keys=True))
