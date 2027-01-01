"""One caller-stream layout launch over two checked compact CHW images."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_pad_stack(src, dst, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                       AH: tl.constexpr, AW: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
                       BLOCK: tl.constexpr):
    plane = tl.program_id(1)
    second = plane >= C
    base = tl.where(second, C * AH * AW + (plane - C) * BH * BW, plane * AH * AW)
    height = tl.where(second, BH, AH)
    width = tl.where(second, BW, AW)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // W, pos % W
    valid = (row < height) & (col < width)
    bits = tl.load(src + base + row * width + col, mask=valid, other=0)
    tl.store(dst + plane * H * W + pos, bits, mask=pos < H * W)


def prepare(recipe, device):
    """Compile and load before registration. Never capture a stream or data pointer."""
    shape = tuple(d.value for d in recipe.destination.shape)
    _, channels, height, width = shape
    spatial = tuple(d.value for slot in recipe.slots for d in slot.source.shape[1:])
    block = 1024
    args = (channels, height, width, *spatial, block)
    grid = (triton.cdiv(height * width, block), 2 * channels, 1)
    with torch.cuda.device(device):
        kernel = _compact_pad_stack.warmup(torch.int32, torch.int32, *args, grid=grid)
        launch = kernel[grid]

    def layout(backing, result):
        launch(backing.view(torch.int32), result.view(torch.int32), *args)

    return shape, device, layout
