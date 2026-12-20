"""CUDA RGB8 packing, imported only for an explicit byte download."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(source, result, count, scale: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < count
    x = tl.load(source + offsets, mask=valid, other=0).to(tl.float32)
    # Match float().clamp(0, 1).mul(255).round().byte(), including NaN -> 0.
    x = tl.where(x > 0, tl.minimum(x, 1.0), 0.0)
    packed = libdevice.float2int_rn(x * scale).to(tl.uint8)
    tl.store(result + offsets, packed, mask=valid)


def download(torch, image, *, scale=255, pinned=True):
    count = image.numel()
    block = 1024
    packed = torch.empty_like(image, dtype=torch.uint8)
    _pack[(triton.cdiv(count, block),)](image, packed, count, scale, BLOCK=block)
    # One blocking D2H on the same current stream. The scratch allocation
    # and the fresh host destination live through completion.
    host = torch.empty(image.shape, device="cpu", dtype=torch.uint8, pin_memory=pinned)
    return host.copy_(packed)
