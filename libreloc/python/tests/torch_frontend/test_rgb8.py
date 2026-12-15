"""Explicit RGB8 output contract, including saturation and nearest-even ties."""

import pytest
import torch


@pytest.mark.gpu
def test_rgb8_all_half_bits_on_consumer_stream(cuda_device):
    pytest.importorskip("triton")
    from reloc_torch.fast import FastTransfers

    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    reference = bits.float().clamp(0, 1).mul(255).round().to(torch.uint8)
    stream = torch.cuda.Stream(device=cuda_device)
    with FastTransfers(cuda_device) as fast, torch.cuda.stream(stream):
        image = bits.repeat(3, 1, 1).to(cuda_device)
        result = fast.download_rgb8(image)
        assert result.is_pinned() and result.dtype == torch.uint8
        assert torch.equal(result, reference.repeat(3, 1, 1))
        assert fast.stats()["logical_transfers"] == 1
        assert fast.stats()["payload_bytes"] == image.numel()

        # Offset source with a partial final block. Keep the first result live.
        other = torch.full((4, 7, 11), .5, device=cuda_device, dtype=torch.float16)
        later = fast.download_rgb8(other[1:])
        assert later.shape == (3, 7, 11) and (later == 128).all()
        assert torch.equal(result, reference.repeat(3, 1, 1))
        assert (other == .5).all()


@pytest.mark.gpu
def test_rgb8_guards_before_launch(cuda_device):
    from reloc_torch.fast import FastTransfers
    from reloc_torch.memory import MemoryBudgetError

    image = torch.zeros((3, 7, 11), device=cuda_device, dtype=torch.float16)
    with FastTransfers(cuda_device, max_scratch_bytes=image.numel() - 1) as fast:
        for bad in (image.cpu(), image.float(), image[0], image[:2], image[:, :0],
                    image.transpose(1, 2), image.detach().requires_grad_(), torch._neg_view(image)):
            with pytest.raises(ValueError):
                fast.download_rgb8(bad)
        with pytest.raises(MemoryBudgetError):
            fast.download_rgb8(image)
        assert fast.stats()["logical_transfers"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        fast.download_rgb8(image)
