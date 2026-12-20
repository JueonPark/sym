import torch
from .measure import measure


def case(x):
    return torch.repeat_interleave(x, 4, dim=-1, output_size=512).cuda()


def inputs():
    return (torch.randn(512, 128),)


if __name__ == "__main__":
    measure(case, inputs())
