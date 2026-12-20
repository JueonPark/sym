import torch
from .measure import measure


def case(x):
    return x.repeat(2, 4, 3).cuda()


def inputs():
    return (torch.randn(128, 32).t(),)


if __name__ == "__main__":
    measure(case, inputs())
