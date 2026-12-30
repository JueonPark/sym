"""Profile warmed DETR assembly separately from the paired latency study."""
import argparse
import json
from pathlib import Path
import random
import sqlite3

from bench.issue401.detr import PAIRS, SEPARATE
from bench.issue401.graph_study import REPEAT
from bench.issue428.extract import extract
from .baseline import Baseline, FX, STACK
from .direct import DIRECT, Direct
from .geometry import BOTH, C2, Geometry, expected_plan
from .keep_fx import KEEP, KeepFX
from .search import Search, describe


class Profile(Baseline):
    samples = 3


class DirectProfile(Direct):
    samples = 3


class SearchProfile(Search):
    samples = 3


class KeepProfile(KeepFX):
    samples = 3


class GeometryProfile(Geometry):
    samples = 3
    # Pair 0 crops exercise the layouts absent from the timed COCO pairs.
    crops = (((320, 512), (320, 512)), ((224, 319), (331, 511)))

    def schedule(self, split):
        cases = super().schedule(split)
        for i, shapes in enumerate(self.crops, start=len(PAIRS)):
            cases[f"pixels/{i}"] = (PAIRS[0][0], *shapes)
        return cases

    def load(self, assets):
        from bench.real_workloads.detr import Batch

        (model, batches), inputs = super().load(assets)
        source = batches[0]
        for shapes in self.crops:
            height, width = map(max, zip(*shapes))
            mask = source.mask.new_zeros((2, height, width))
            images = []
            for i, (h, w) in enumerate(shapes):
                images.append(source.images[i][:, :h, :w].contiguous())
                mask[i, :h, :w] = True
            batches.append(Batch(source.ids, images, height, width, mask))
        return (model, batches), inputs


def direct_activity(record, batch_bytes, shapes, *, path=None):
    """Match the ordered CUDA work to the original valid rectangles."""
    plan = expected_plan(path or DIRECT, shapes)
    suffix = {"contiguous": "", "2d": "2D", "3d": "3D"}
    copy_sizes, copy_apis = [], []
    for (h, w), mode in zip(shapes, plan["copy_modes"], strict=True):
        if mode == "per_plane":
            copy_sizes.extend([h*w*4]*3)
            copy_apis.extend(["cudaMemcpy2DAsync"]*3)
        else:
            copy_sizes.append(h*w*12)
            copy_apis.append(f"cudaMemcpy{suffix[mode]}Async")
    if [copy[2] for copy in record["copies"]] != copy_sizes or record["kernels"]:
        raise ValueError("unexpected direct stack plane size, order or kernel")
    if path in (C2, BOTH):
        height, width = map(max, zip(*shapes))
        sizes = [n for h, w in shapes for n in (h*(width-w)*12, (height-h)*width*12) if n]
    else:
        sizes = [batch_bytes]
    # A single cudaMemset3DAsync can produce a CUPTI event per RGB plane.
    expanded = []
    for size, mode in zip(sizes, plan["fill_modes"], strict=True):
        expanded.extend([size//3]*3 if mode == "3d" else [size])
    if [fill[1] for fill in record["fills"]] not in (sizes, expanded):
        raise ValueError("unexpected direct stack fill sizes")
    streams = record["copy_streams"]
    if len(streams) != len(copy_sizes) or len(set(streams)) != 1:
        raise ValueError("expected direct copies on one stream")
    previous = duration = 0
    for value, _, stream, start, end in record["fills"]:
        if value or stream != streams[0] or not previous <= start < end <= record["copies"][0][-2]:
            raise ValueError("expected zero fill before all copies on one stream")
        previous = end
        duration += end-start
    # The timing harness synchronizes the device at either boundary.
    names = [name for name, *_ in record["runtime"]
             if name.startswith(("cudaMem", "cudaMalloc", "cudaFree"))
             or name.endswith("Synchronize")]
    fill_apis = [f"cudaMemset{suffix[mode]}Async" for mode in plan["fill_modes"]]
    expected = (["cudaDeviceSynchronize"] + fill_apis + copy_apis
                + ["cudaStreamSynchronize", "cudaDeviceSynchronize"])
    if names != expected:
        raise ValueError("unexpected direct stack submission or completion")
    row = dict(zero_bytes=sum(sizes), fill_ns=duration,
               pitched_calls=copy_apis.count("cudaMemcpy2DAsync"), stream_syncs=1)
    if path is not None:  # Preserve the original C1 report format.
        row.update(copy_apis=copy_apis, fill_apis=fill_apis, fill_events=len(record["fills"]))
    return row


def activity(record, expected, *, eager_shapes=None):
    copies = record["copies"]
    extra = {}
    if eager_shapes is not None:
        # Eager pad clones inputs that already cover their entire slot.
        height, width = map(max, zip(*eager_shapes))
        sizes = [h*w*12 for h, w in eager_shapes if (h, w) == (height, width)]
        clones = [copy for copy in copies if copy[0] == 8]
        if ([copy[2] for copy in clones] != sizes
                or any(not 0 <= start < end <= record["wall_ns"] for *_, start, end in clones)):
            raise ValueError("unexpected eager D2D clone")
        extra = dict(d2d_bytes=sum(sizes), d2d_copies=len(clones),
                     d2d_ns=sum(end-start for *_, start, end in clones))
        copies = [copy for copy in copies if copy[0] != 8]
    if any(kind != 1 for kind, *_ in copies):
        raise ValueError("unexpected transfer in DETR assembly")
    total = sum(copy[2] for copy in copies)
    if total != expected:
        raise ValueError(f"unexpected H2D payload {total}, expected {expected}")
    # The extractor sorts by GPU start. Concurrent streams can overlap.
    first = previous = end = copies[0][-2]
    active = 0
    for _, _, _, start, stop in copies:
        if not 0 <= previous <= start < stop <= record["wall_ns"]:
            raise ValueError("invalid or out-of-order H2D interval")
        previous = start
        active += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(h2d_bytes=total, copies=len(copies), active_ns=active,
                span_ns=end-first, kernels=len(record["kernels"]), **extra)


def pixel_cases(study):
    return [name for name in study.schedule("validation") if name.startswith("pixels/")]


def search_activity(record, name, arm):
    """Validate the actual H2D source and count synchronization inside the range."""
    # Staged paths use pageable staging even for a pinned input tensor.
    pinned = describe(name)["pinned"] and arm not in (STACK, SEPARATE)
    uploads = [c for c in record["copies"] if c[0] == 1]
    if any(c[1] != int(pinned) for c in uploads):
        raise ValueError(f"unexpected H2D source pinning for {name} on {arm}")
    sync = [api for api, *_ in record["runtime"] if api.endswith("Synchronize")]
    if (sync.count("cudaDeviceSynchronize") != 2 or sync[0] != sync[-1]
            or any(api not in ("cudaStreamSynchronize", "cudaEventSynchronize") for api in sync[1:-1])):
        raise ValueError("unexpected synchronization boundaries")
    return dict(pinned_bytes=sum(c[2] for c in uploads if c[1] == 1),
                before_h2d_ns=uploads[0][-2], kernel_ns=sum(b-a for _, a, b in record["kernels"]),
                stream_syncs=sync.count("cudaStreamSynchronize"), event_syncs=sync.count("cudaEventSynchronize"))


def verify_delegation(arms):
    keys = ("h2d_bytes", "copies", "pinned_bytes", "stream_syncs", "event_syncs", "kernel_names")
    baseline = arms[FX][0]
    for arm in (FX, REPEAT, KEEP):
        for row in arms[arm]:
            if any(row[k] != baseline[k] for k in keys):
                raise ValueError("delegation changed CUDA activity")


def collect(assets, *, direct=False, geometry=False, study=None):
    import torch

    if study is None:
        study = GeometryProfile() if geometry else DirectProfile() if direct else Profile()
    torch.manual_seed(430)
    torch.set_num_threads(study.execution["threads"])
    rng = random.Random(430)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        workload, _ = study.load(assets)
        for name in pixel_cases(study):
            case = study.run(name, workload, None, 0, rng, trace=True)
            study.verify(name, case, None)


def report(records, *, direct=False, geometry=False, study=None):
    if study is None:
        study = GeometryProfile() if geometry else DirectProfile() if direct else Profile()
    extended = isinstance(study, Geometry)
    ranges = records.copy()
    output = {}
    for name in pixel_cases(study):
        wires = study.wires(name)
        _, *shapes = study.schedule("validation")[name]
        arms = output[name] = {}
        for arm, expected in (wires | {"eager": wires[FX]}).items():
            rows = arms[arm] = []
            for i in range(study.samples):
                tag = f"430:{name}:{arm}:{i}"
                if tag not in ranges:
                    raise ValueError(f"missing CUDA range {tag}")
                record = ranges.pop(tag)
                row = activity(record, expected, eager_shapes=shapes if extended and arm == "eager" else None)
                if isinstance(study, Direct) and arm in study.modes:
                    row.update(direct_activity(record, wires[STACK], shapes, path=arm if extended else None))
                if isinstance(study, Search):
                    row.update(search_activity(record, name, arm))
                    row["kernel_names"] = [k for k, *_ in record["kernels"]]
                rows.append(row)
        if isinstance(study, KeepFX):
            verify_delegation(arms)
    if ranges:
        raise ValueError("unmatched CUDA ranges")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "extract", "report"))
    modes = parser.add_mutually_exclusive_group()
    parser.set_defaults(profile=Profile)
    for flag, cls, help_text in (
        ("--keep-fx", KeepProfile, "trace intact Inductor through Sym"),
        ("--search", SearchProfile, "trace the pinned and pageable COCO search"),
        ("--geometry", GeometryProfile, "compare C1, C2, C3 and both"),
        ("--direct", DirectProfile, "include C1 and check zero fill and submissions"),
    ):
        modes.add_argument(flag, action="store_const", dest="profile", const=cls, help=help_text)
    parser.add_argument("path", type=Path, help="COCO root, Nsight SQLite export or extracted JSON ranges")
    args = parser.parse_args()
    study = args.profile()
    if args.command == "collect":
        collect(args.path, study=study)
    elif args.command == "extract":
        with sqlite3.connect(args.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            records = extract(db, prefix="430", details=isinstance(study, Direct))
            if isinstance(study, Search):
                names = dict(db.execute("SELECT id, value FROM StringIds"))
                for record in records.values():
                    for kernel in record["kernels"]:
                        kernel[0] = names[kernel[0]]
            print(json.dumps(records, sort_keys=True))
    else:
        result = report(json.loads(args.path.read_text()), study=study)
        print(json.dumps(result, indent=2, sort_keys=True))
