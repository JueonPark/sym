import torch
from .measure import measure

if __name__ == "__main__":
    measure(lambda x, ids: x.index_select(0, ids).half().cuda(),
            (torch.randn(65536, 100), torch.randint(65536, (8192,))), dynamic=True)
