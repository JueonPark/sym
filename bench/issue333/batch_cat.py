import torch
from .measure import measure


def case(a, b, c):
    return torch.concatenate([a.cuda(), b.cuda(), c.cuda()], dim=-2)


def inputs():
    return (torch.randn(512, 128), torch.empty(0, 128), torch.randn(123, 128))


if __name__ == "__main__":
    measure(case, inputs())
