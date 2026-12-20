import torch
from .measure import measure


def case(x):
    a, _, b = torch.split(x, [4, 0, 12])
    return b.cuda(), a.cuda(), b


def inputs():
    return (torch.randn(16, 2, 128, 64),)


if __name__ == "__main__":
    measure(case, inputs())
