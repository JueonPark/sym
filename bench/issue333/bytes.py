"""Pass the #298 realesrgan asset directory. Only the byte boundary is compiled."""
import sys
from pathlib import Path

import torch
from reloc_torch import _rgb8
from reloc_torch.fast import FastTransfers
from bench.real_workloads import realesrgan as rr
from .measure import measure


def original(x):
    return (x.cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)


def gpu(x):
    return (x.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu()


if __name__ == "__main__":
    assets = Path(sys.argv[1])
    device = torch.device("cuda:0")
    with torch.inference_mode(), FastTransfers(device, contexts=1) as owner:
        model = rr.load_model(torch, assets, device)

        def prepare(x):
            return rr.forward(model, x, device)

        controls = dict(gpu=gpu, compiled_gpu=torch.compile(gpu, fullgraph=True),
                        widened=lambda x: original(x.float().cpu()),
                        direct=lambda x: _rgb8.download(torch, x, pinned=False),
                        explicit_pinned=owner.download_rgb8)
        for width in (320, 640, 960):
            image = rr.image_tensor(torch, assets / "dog.jpg", (width, width * 9 // 16))
            measure(original, (prepare(image),), controls=controls)
            measure(original, (image,), prepare=prepare, controls=controls, rounds=6)
