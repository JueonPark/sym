"""Copy a single plane per batch item, followed by pointwise compute."""
import torch

from .slice_window import benchmark


def plane(x):
    return x[:, -2]


if __name__ == "__main__":
    benchmark(plane, torch.arange(2048 * 4 * 1024, dtype=torch.float32).reshape(2048, 4, 1024) - 2**22)
