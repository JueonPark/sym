import torch
from .measure import measure


def case(x, mask):
    return x.masked_fill(mask, -float("inf")).cuda()


def inputs():
    return (torch.rand(512, 512), torch.rand(512, 1) > .5)


if __name__ == "__main__":
    measure(case, inputs())
