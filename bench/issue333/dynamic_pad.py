import torch
from .measure import measure


def case(x, other):
    width = other.shape[-1] - x.shape[-1]
    return torch.nn.functional.pad(x.cuda(), (0, width), value=2.)


def inputs():
    return (torch.randn(3, 192, 256), torch.randn(3, 192, 384))


if __name__ == "__main__":
    measure(case, inputs(), dynamic=True)
