import torch
from .measure import measure


def case(x):
    return x[1:-2:2].cuda()


def inputs():
    return (torch.randn(32, 4096),)


if __name__ == "__main__":
    measure(case, inputs(), dynamic=True)
