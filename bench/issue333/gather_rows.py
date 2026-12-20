import torch
from .measure import measure


def case(x, indices):
    return torch.gather(x, -1, indices).half().cuda()


def inputs():
    return (torch.randn(128, 256), torch.randint(256, (128, 64)))


if __name__ == "__main__":
    measure(case, inputs())
