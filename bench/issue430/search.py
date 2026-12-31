"""Frozen DETR comparison on COCO. Time assembly and selected complete requests."""
import hashlib
from io import BytesIO
from statistics import median
import sys
from zipfile import ZipFile

from bench.issue401.detr import FX, PAIRS, REVISION
from bench.issue401.graph_study import REPEAT
from .baseline import paired_gains
from .geometry import Geometry


# COCO IDs, then processed heights and widths. Pair 3 reverses pair 0.
# Pairs 12 onwards share no image with the exploration set.
PAIR_LIST = (
    *PAIRS.values(),
    ((298251, 42102), (331, 1333), (1333, 512)),  # 3  68.4%
    ((1584, 3501), (800, 800), (800, 800)),  # 4  0.0%
    ((1000, 1503), (800, 1066), (800, 1066)),  # 5  0.0%
    ((7386, 10764), (800, 1200), (800, 1207)),  # 6  0.3%
    ((1425, 1532), (800, 1000), (800, 1066)),  # 7  3.1%
    ((724, 9378), (1066, 800), (800, 1200)),  # 8  29.1%
    ((51598, 30675), (1333, 750), (750, 1333)),  # 9  43.7%
    ((129945, 152686), (666, 1333), (800, 1280)),  # 10  10.4%
    ((263969, 134034), (800, 839), (842, 800)),  # 11  4.8%
    ((1353, 2532), (1066, 800), (1066, 800)),  # 12  0.0%
    ((76211, 184791), (800, 1024), (800, 1024)),  # 13  0.0%
    ((4765, 268831), (800, 800), (800, 1024)),  # 14  10.9%
    ((21604, 42070), (1000, 800), (800, 1000)),  # 15  20.0%
    ((260106, 50145), (1200, 800), (800, 1200)),  # 16  33.3%
    ((206271, 554266), (1333, 673), (527, 1333)),  # 17  55.0%
    ((221502, 8277), (666, 1333), (800, 800)),  # 18  28.4%
    ((60899, 262440), (1333, 750), (1280, 800)),  # 19  5.1%
)
HOLDOUT = 12
DETECT = (0, 13, 14, 15, 17)
PINNING = ("pageable", "pinned")


def describe(name):
    pair, pinned = divmod(int(name.split("/")[1]), 2)
    ids, (h, w), (y, x) = PAIR_LIST[pair]
    output = 24*max(h, y)*max(w, x)
    return dict(pair=pair, ids=ids, held_out=pair >= HOLDOUT, pinned=bool(pinned),
                output_bytes=output, padding_pct=100*(output-12*(h*w+y*x))/output)


def qualify(a, repeat, candidate, *, detector):
    """A local screen with two references. Keep the detector gate separate."""
    gains = [paired_gains(ref["p50_us"], candidate["p50_us"]) for ref in (a, repeat)]
    tails = [paired_gains(ref["p95_us"], candidate["p95_us"]) for ref in (a, repeat)]
    result = dict(p95_gain_pct=[t["median_pct"] for t in tails])
    if detector:
        result["noninferior"] = all(g["ci95_pct"][0] >= -1 and t["median_pct"] >= -1
                                     for g, t in zip(gains, tails, strict=True))
    else:
        noise = median(abs(100*(x-y)/x) for x, y in zip(a["p50_us"], repeat["p50_us"], strict=True))
        result["thresholds"] = [
            pct for pct in (2, 3)
            if all(g["median_pct"] >= pct and g["median_pct"] > noise
                   and g["ci95_pct"][0] > 0 and g["faster_processes"] >= 6 for g in gains)
        ]
    return result


class Search(Geometry):
    execution = dict(Geometry.execution, pinning=list(PINNING), held_out_from=HOLDOUT,
                     detector_pairs=list(DETECT), pairs=[list(map(list, pair)) for pair in PAIR_LIST])

    def schedule(self, split):
        return {f"{endpoint}/{2*i+p}": pair for i, pair in enumerate(PAIR_LIST)
                for p in range(2) for endpoint in ("pixels", "request")
                if endpoint == "pixels" or i in DETECT}

    def load(self, assets):
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor
        from bench.real_workloads.detr import Batch, MODEL

        (model, original), inputs = super().load(assets)
        processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        images = {k: x for b in original for k, x in zip(b.ids, b.images, strict=True)}
        batches = []
        with ZipFile(assets/"val2017.zip") as archive:
            for ids, *shapes in PAIR_LIST:
                for k in ids:
                    if k not in images:
                        with Image.open(BytesIO(archive.read(f"val2017/{k:012d}.jpg"))) as photo:
                            pixels = processor(photo.convert("RGB"), do_pad=False, return_tensors="pt")
                            images[k] = pixels["pixel_values"][0].contiguous()
                height, width = map(max, zip(*shapes))
                mask = torch.zeros((2, height, width), dtype=torch.bool)
                for j, (h, w) in enumerate(shapes):
                    mask[j, :h, :w] = True
                mask = mask.cuda()
                for pinned in (False, True):
                    tensors = [images[k].pin_memory() if pinned else images[k] for k in ids]
                    for x, (h, w) in zip(tensors, shapes, strict=True):
                        if (x.shape != (3, h, w) or x.dtype != torch.float32 or not x.is_contiguous()
                                or x.is_pinned() != pinned or x.storage_offset()):
                            raise ValueError(f"changed source layout for COCO {ids}")
                    batches.append(Batch(ids, tensors, height, width, mask))
        hashes = {str(k): hashlib.sha256(x.numpy().tobytes()).hexdigest() for k, x in images.items()}
        return (model, batches), dict(inputs, image_sha256=hashes)

    def run(self, name, *args, **kwargs):
        print(name, flush=True, file=sys.stderr)
        return super().run(name, *args, **kwargs)

    def summarize(self, name, cases):
        rows = super().summarize(name, cases)
        for arm in self.modes:
            rows[arm].update(qualify(rows[FX], rows[REPEAT], rows[arm],
                                     detector=name.startswith("request/")))
        return dict(input=describe(name), arms=rows)

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        for arm in self.modes:
            resources = case["graphs"][arm]["stats"]["transfer_resources"]
            if resources["failures"] or resources["typed"]["peak_live_bytes"]:
                raise ValueError("unexpected native scratch or transfer failure")


STUDY = Search()

if __name__ == "__main__":
    STUDY.main("bench.issue430.search", __doc__)
