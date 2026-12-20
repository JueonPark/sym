import torch
from .measure import measure


def case(x):
    dst = torch.full((2, 3, 256, 256), -1., device="cuda")
    dst[1, :, 32:224, :].copy_(x)
    return dst


def inputs():
    return (torch.randn(3, 192, 256),)


if __name__ == "__main__":
    measure(case, inputs())
