import torch
from .measure import measure


def case(x):
    return x[:, -1, :].cuda()


def inputs():
    return (torch.randn(8, 32, 1024),)


if __name__ == "__main__":
    measure(case, inputs())
