import torch
from .measure import measure


def case(a, b):
    u = torch.nn.functional.pad(a.cuda(), (0, 64))
    v = torch.nn.functional.pad(b.cuda(), (0, 0, 0, 64))
    return torch.stack([u, v], dim=-4)


def inputs():
    return (torch.randn(3, 256, 192), torch.randn(3, 192, 256))


if __name__ == "__main__":
    measure(case, inputs())
