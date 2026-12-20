import torch
from .measure import measure


def case(x):
    return x.expand(4, 256, -1).cuda()


def inputs():
    return (torch.randn(1, 512),)


if __name__ == "__main__":
    measure(case, inputs())
