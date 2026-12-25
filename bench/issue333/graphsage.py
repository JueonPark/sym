"""Pass the #298 graphsage-products.pt path as the first argument."""
import sys
import torch
from bench.real_workloads.graphsage import make_model
from .measure import measure


def check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=.003, atol=.003)
    torch.testing.assert_close(actual.argmax(1), expected.argmax(1))


if __name__ == "__main__":
    data = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
    features = data["features"]
    model = make_model(torch, features.size(1), data["hidden"], data["classes"])
    model.load_state_dict(data["weights"])
    model.eval().to(device="cuda", dtype=torch.float16)

    def request(batch):
        x = features.index_select(0, batch["node_ids"]).half().cuda()
        return model(x, batch["edges"].cuda(), batch["seeds"])

    measure(request, (data["trace"][0],), dynamic=True, check=check)
