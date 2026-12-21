"""Transfer a fixed-width feature range from a batch of CPU rows."""
import torch

from .slice_window import benchmark


def features(x):
    return torch.narrow(x, -1, -768, 512)


if __name__ == "__main__":
    benchmark(features, torch.arange(4096 * 1024, dtype=torch.float32).reshape(4096, 1024) - 2**21)
