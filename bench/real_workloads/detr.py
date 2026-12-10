"""Pretrained DETR-R50 on COCO val2017 with real mixed-aspect batches."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter_ns

from .common import add_options, checkpoint_revision, cuda_environment, measure, save_report


MODEL = "facebook/detr-resnet-50"


@dataclass
class Batch:
    ids: tuple
    images: list
    height: int
    width: int
    mask: object


def load_requests(torch, processor, args, device):
    from PIL import Image

    entries = json.loads(args.annotations.read_text(encoding="utf-8"))["images"]
    entries.sort(key=lambda x: (x["width"] / x["height"], x["id"]))
    if args.batches < 1 or args.batches * 2 > len(entries):
        raise ValueError("Invalid number of COCO batches")
    requests = []
    for i in range(args.batches):
        pair = (entries[i], entries[-1 - i])
        images = []
        for entry in pair:
            with Image.open(args.images / entry["file_name"]) as photo:
                tensor = processor(photo.convert("RGB"), do_pad=False, return_tensors="pt")
                images.append(tensor["pixel_values"][0].contiguous())
        height = max(image.shape[-2] for image in images)
        width = max(image.shape[-1] for image in images)
        mask = torch.zeros((2, height, width), dtype=torch.bool)
        for i, image in enumerate(images):
            mask[i, :image.shape[-2], :image.shape[-1]] = True
        requests.append(Batch(tuple(x["id"] for x in pair), images, height, width, mask.to(device)))
    return requests


def pad_spec(owner, image, batch):
    from reloc_torch.recipe import Fill, Pad, Recipe, TensorSpec
    from reloc_torch.symbolic import Const, dense_strides

    source = tuple(map(Const, image.shape))
    dest = tuple(map(Const, (3, batch.height, batch.width)))
    fill = Fill("float32", 0)
    pads = tuple(
        Pad(axis, Const(0), Const(padding), fill)
        for axis, padding in ((1, batch.height - image.shape[1]), (2, batch.width - image.shape[2]))
        if padding
    )
    if not pads:
        return None
    src_spec = TensorSpec(source, dense_strides(source), Const(0), "float32")
    dst_spec = TensorSpec(dest, dense_strides(dest), Const(0), "float32")
    return owner.layout(Recipe(src_spec, pads, dst_spec, "h2d"), image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="COCO val2017 directory")
    parser.add_argument("--annotations", type=Path, required=True, help="instances_val2017.json")
    parser.add_argument("--revision", help="Checkpoint commit SHA; defaults to the current published commit")
    parser.add_argument("--batches", type=int, default=20)
    add_options(parser)
    args = parser.parse_args()
    torch, device = cuda_environment(args)
    from transformers import AutoImageProcessor, DetrForObjectDetection
    from reloc_torch.fast import FastTransfers
    from torch.nn import functional as F

    args.revision = checkpoint_revision(MODEL, args.revision)
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=args.revision)
    model = DetrForObjectDetection.from_pretrained(MODEL, revision=args.revision).eval().to(device)
    requests = load_requests(torch, processor, args, device)
    with torch.inference_mode(), FastTransfers(device, gather_threads=args.threads, contexts=1) as owner:
        start = perf_counter_ns()
        programs = {batch.ids: [pad_spec(owner, image, batch) for image in batch.images] for batch in requests}
        prepare_ms = (perf_counter_ns() - start) / 1e6
        if any(not any(pair) for pair in programs.values()):
            raise RuntimeError("A selected batch contains no padded images")

        def detect(pixels, batch):
            result = model(pixel_values=pixels, pixel_mask=batch.mask)
            return result.logits, result.pred_boxes

        def host_batch(batch):
            pixels = torch.zeros((2, 3, batch.height, batch.width), pin_memory=True)
            for dest, image in zip(pixels, batch.images, strict=True):
                dest[:, :image.shape[1], :image.shape[2]].copy_(image)
            return detect(pixels.to(device, non_blocking=True), batch)

        def gpu_pad(batch):
            padded = [
                F.pad(image.to(device), (0, batch.width - image.shape[2], 0, batch.height - image.shape[1]))
                for image in batch.images
            ]
            return detect(torch.stack(padded), batch)

        def sym_pad(batch):
            pixels = [
                image.to(device) if program is None else program.execute(image, device_layout=False)
                for program, image in zip(programs[batch.ids], batch.images, strict=True)
            ]
            return detect(torch.stack(pixels), batch)

        def check(found, expected):
            for lhs, rhs in zip(found, expected, strict=True):
                torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-4)

        rows = measure(torch, device, {"torch_host_batch": host_batch, "torch_gpu_pad": gpu_pad, "sym": sym_pad},
                       requests, check, args, sym_stats=owner.stats)
        save_report(torch, device, args, model=MODEL, preparation_ms=prepare_ms, measurements=rows,
                    dataset="COCO val2017", mask="common GPU-resident shape mask", sym_stats=owner.stats(),
                    batches=[{"image_ids": b.ids, "source_shapes": [list(i.shape) for i in b.images],
                              "padded_hw": [b.height, b.width]} for b in requests])


if __name__ == "__main__":
    main()
