import torch
from .measure import measure


def restore(q, s):
    a = q.to("cuda", non_blocking=True)
    b = s.to("cuda", non_blocking=True)
    return (a.float() * b[:, None]).half()


if __name__ == "__main__":
    measure(restore, (torch.randint(-128, 128, (3072, 1920), dtype=torch.int8, pin_memory=True),
                      torch.rand(3072, pin_memory=True)))
