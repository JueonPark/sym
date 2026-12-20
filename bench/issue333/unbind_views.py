import torch
from .measure import measure


def case(x):
    kv = x.cuda()
    return kv.unbind(0)


def inputs():
    return (torch.randn(16, 2, 128, 64),)


if __name__ == "__main__":
    measure(case, inputs())
