import torch
from .measure import measure

if __name__ == "__main__":
    measure(lambda x: x.to("cuda", non_blocking=True),
            (torch.randn(12, 2, 512, 512, dtype=torch.half, pin_memory=True),))
