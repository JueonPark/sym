import torch
from .measure import measure


def case(x):
    return x.transpose(0, 1).contiguous().cuda()


def inputs():
    return (torch.arange(512 * 512, dtype=torch.int64).reshape(512, 512),)


if __name__ == "__main__":
    measure(case, inputs())
