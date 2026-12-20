import torch
from .measure import measure


def case(x):
    pieces = x.chunk(6, dim=-2)
    return pieces[0].cuda(), pieces[-1].cuda(), pieces


def inputs():
    return (torch.randn(16, 2, 128, 64),)


if __name__ == "__main__":
    measure(case, inputs())
