"""Freeze disjoint seed sets from the ogbn-products test split for #435."""
import argparse
import gzip
from itertools import product
from pathlib import Path


def sample(archive, root, output, seed, large):
    import torch
    from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage
    from torch_geometric.loader import NeighborLoader

    torch.set_num_threads(8)
    torch.manual_seed(seed)
    original = torch.load(archive, map_location="cpu", weights_only=True)
    used = {int(i) for batch in original["trace"] for i in batch["node_ids"][:batch["seeds"]]}
    with gzip.open(root / "split/sales_ranking/test.csv.gz", "rt") as f:
        choices = torch.tensor([int(x) for x in f if int(x) not in used])
    choices = choices[torch.randperm(len(choices))]
    with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        graph = torch.load(root / "processed/geometric_data_processed.pt", map_location="cpu",
                           weights_only=True)[0]
    if not torch.equal(graph.x, original["features"]):
        raise ValueError("ogbn-products features differ from the frozen training archive")
    del graph.x
    loader = NeighborLoader(graph, num_neighbors=[10, 10, 10], input_nodes=choices,
                            batch_size=256, shuffle=False, num_workers=0)
    trace = {}
    cursor = 0
    for sizes in [(4, 16, 32, 64, 128, 256, 512, 1024), (1536, 2048, 4096) if large else ()]:
        for split, seeds in product(("explore", "confirm"), sizes):
            ids = choices[cursor:cursor + seeds]
            cursor += seeds
            batch = loader.collate_fn(torch.arange(cursor - seeds, cursor))
            if not torch.equal(batch.n_id[:seeds], ids) or used.intersection(ids.tolist()):
                raise ValueError("repeated seed nodes or misaligned neighborhood")
            used.update(ids.tolist())
            trace[f"{split}-{seeds}"] = dict(node_ids=batch.n_id.clone(), edges=batch.edge_index.clone(),
                                             seeds=seeds)
            print(split, seeds, len(batch.n_id), batch.edge_index.size(1), flush=True)
    with output.open("xb") as f:
        torch.save(dict(seed=seed, trace=trace), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Processed ogbn_products directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=435)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    sample(args.archive, args.root, args.output, args.seed, args.large)
