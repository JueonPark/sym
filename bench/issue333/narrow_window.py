import torch
from .measure import measure


def case(x):
    return torch.narrow(x, -2, -32, 16).cuda()


def inputs():
    return (torch.randn(130, 1024)[2:],)


if __name__ == "__main__":
    measure(case, inputs())
