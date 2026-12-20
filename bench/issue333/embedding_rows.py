import torch
from .measure import measure


def case(x, indices):
    return torch.nn.functional.embedding(indices, x, padding_idx=0).half().cuda()


def inputs():
    return (torch.randn(4096, 128), torch.randint(4096, (16, 128)))


if __name__ == "__main__":
    measure(case, inputs())
