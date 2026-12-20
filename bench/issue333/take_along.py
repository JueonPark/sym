import torch
from .measure import measure


def case(x, indices):
    return torch.take_along_dim(x, indices, dim=-1).cuda()


def inputs():
    return (torch.randn(32, 256), torch.randint(256, (1, 64)))


if __name__ == "__main__":
    measure(case, inputs())
