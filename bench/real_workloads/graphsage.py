"""Train GraphSAGE on ogbn-products and benchmark its real sampled inference."""

import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

from .common import add_options, cuda_environment, measure, save_report


def make_model(torch, input_dim, hidden, classes):
    class GraphSAGE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            dims = (input_dim, hidden, hidden, classes)
            self.self_layers = torch.nn.ModuleList(
                torch.nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:], strict=True)
            )
            self.neighbor_layers = torch.nn.ModuleList(
                torch.nn.Linear(i, o, bias=False) for i, o in zip(dims[:-1], dims[1:], strict=True)
            )

        def forward(self, x, edges, seeds):
            source, dest = edges
            degree = x.new_zeros((len(x),), dtype=torch.float32)
            degree.index_add_(0, dest, degree.new_ones(dest.shape))
            for i, (local, neighbors) in enumerate(zip(self.self_layers, self.neighbor_layers, strict=True)):
                summed = torch.zeros_like(x, dtype=torch.float32).index_add_(
                    0, dest, x.index_select(0, source).float(),
                )
                mean = (summed / degree.clamp_min(1).unsqueeze(1)).to(x.dtype)
                x = local(x) + neighbors(mean)
                if i < len(self.self_layers) - 1:
                    x = x.relu()
            return x[:seeds]

    return GraphSAGE()


def prepare(args):
    import ogb
    import torch
    import torch_geometric
    from ogb.nodeproppred import PygNodePropPredDataset
    from torch_geometric.loader import NeighborLoader

    if args.artifact.exists():
        raise FileExistsError(args.artifact)
    if min(args.epochs, args.steps, args.batches, args.batch_size, args.hidden, args.threads) < 1:
        raise ValueError("Training and trace limits must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dataset = PygNodePropPredDataset("ogbn-products", root=str(args.data))
    graph, splits = dataset[0], dataset.get_idx_split()
    features = graph.x.contiguous()
    # Sample the graph without fetching features a second time in the loader.
    del graph.x
    loader_options = {"num_neighbors": [10, 10, 10], "batch_size": args.batch_size, "num_workers": 0}
    train = NeighborLoader(graph, input_nodes=splits["train"], shuffle=True, **loader_options)
    held_out = torch.randperm(len(splits["test"]), generator=torch.Generator().manual_seed(args.seed))
    held_out = splits["test"].index_select(0, held_out)
    test = NeighborLoader(graph, input_nodes=held_out, shuffle=False, **loader_options)
    model = make_model(torch, features.shape[1], args.hidden, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    steps, losses = 0, []
    for _ in range(args.epochs):
        model.train()
        for batch in islice(train, args.steps):
            optimizer.zero_grad(set_to_none=True)
            x = features.index_select(0, batch.n_id).to(device)
            logits = model(x, batch.edge_index.to(device), batch.batch_size)
            labels = batch.y[:batch.batch_size, 0].to(device)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            steps += 1
    if steps == 0:
        raise RuntimeError("No real training batches were consumed")
    model.eval()
    trace, good, total = [], 0, 0
    with torch.inference_mode():
        for batch in islice(test, args.batches):
            x = features.index_select(0, batch.n_id).to(device)
            labels = batch.y[:batch.batch_size, 0].clone()
            predictions = model(x, batch.edge_index.to(device), batch.batch_size).argmax(1).cpu()
            good += int((predictions == labels).sum())
            total += batch.batch_size
            trace.append({"node_ids": batch.n_id.clone(), "edges": batch.edge_index.clone(),
                          "seeds": batch.batch_size, "labels": labels})
    if not trace:
        raise RuntimeError("No real test neighborhoods were captured")
    with args.artifact.open("xb") as output:
        torch.save({
            "dataset": "ogbn-products", "features": features, "trace": trace,
            "weights": model.cpu().state_dict(), "hidden": args.hidden, "classes": dataset.num_classes,
            "training_steps": steps, "training_seed": args.seed, "training_losses": losses,
            "test_accuracy_fp32": good / total, "ogb_version": str(ogb.__version__),
            "pyg_version": str(torch_geometric.__version__),
        }, output)


def staging_chunk(payloads, budget):
    """Pick one indexed-gather schedule for a frozen FP16 feature trace."""
    chunk = 4 << 20
    if budget < chunk:
        raise ValueError("Staging must cover the native small-transfer path (4 MiB)")
    # Four full chunks leave work for both slots after the first upload.
    # Each pinned slot may retain 12.5% headroom. Leave the native schedule
    # (including whole-wire streaming) in place for small or mixed traces.
    if min(payloads) >= 4 * chunk and budget >= 2 * (chunk + chunk // 8):
        return chunk
    return None


def chunk_override(schedule, payloads, budget):
    """Only the historical #304 control may inspect the frozen trace."""
    return staging_chunk(payloads, budget) if schedule == "trace304" else None


def benchmark(args):
    torch, device = cuda_environment(args)
    import pyreloc
    from reloc_torch.fast import FastTransfers
    from reloc_torch.recipe import Cast, IndexSelect, Recipe, TensorSpec
    from reloc_torch.symbolic import Const, Symbol, dense_strides

    archive = torch.load(args.artifact, map_location="cpu", weights_only=True)
    if archive["dataset"] != "ogbn-products" or archive["training_steps"] < 1:
        raise ValueError("Pass an artifact produced by the real OGB preparation command")
    features, requests = archive["features"], archive["trace"]
    model = make_model(torch, features.shape[1], archive["hidden"], archive["classes"])
    model.load_state_dict(archive["weights"], strict=True)
    model.eval().to(device=device, dtype=torch.float16)
    columns, n, k = Const(features.shape[1]), Symbol("s0"), Symbol("k")
    source, result = (n, columns), (k, columns)
    recipe = Recipe(
        TensorSpec(source, dense_strides(source), Const(0), "float32"),
        (IndexSelect(TensorSpec((k,), (Const(1),), Const(0), "int64")), Cast("float16", "ieee_rne")),
        TensorSpec(result, dense_strides(result), Const(0), "float16"),
        "h2d",
    )
    if args.staging_mib is None:
        args.staging_mib = 9 if args.schedule == "trace304" else 32
    if args.staging_mib <= 0:
        raise ValueError("staging-mib must be positive")
    auto = args.schedule == "auto"
    if args.calibration and not auto:
        raise ValueError("--calibration requires --schedule auto")
    calibration = pyreloc.load_calibration(str(args.calibration)) if args.calibration else None
    budget = args.staging_mib << 20
    chunk = chunk_override(args.schedule, (len(b["node_ids"]) * features.shape[1] * 2 for b in requests), budget)
    with torch.inference_mode(), FastTransfers(
        device, gather_threads=args.threads, contexts=1, n_buffers=2,
        chunk_size=chunk, max_scratch_bytes=budget, pinning=args.pinning,
    ) as owner:
        start = perf_counter_ns()
        program = owner.indexed(recipe)
        prepare_ms = (perf_counter_ns() - start) / 1e6

        def torch_fetch(indices):
            return features.index_select(0, indices).half().to(device)

        def sym_fetch(indices):
            return program.execute(features, indices, auto_schedule=auto, calibration=calibration,
                                   pipeline=args.schedule != "whole")

        def run(batch, fetch):
            x = fetch(batch["node_ids"])
            return model(x, batch["edges"].to(device), batch["seeds"])

        for batch in requests:
            indices = batch["node_ids"]
            torch.testing.assert_close(sym_fetch(indices), torch_fetch(indices), rtol=0, atol=0)

        def check(lhs, rhs):
            torch.testing.assert_close(lhs, rhs, rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(lhs.argmax(1), rhs.argmax(1))

        with torch.autocast("cuda", enabled=False):
            rows = measure(torch, device, {"torch": lambda b: run(b, torch_fetch),
                                           "sym": lambda b: run(b, sym_fetch)},
                           requests, check, args, sym_stats=owner.stats,
                           sym_response=(lambda: program.last_schedule) if auto else None)
        sampled_rows = [len(batch["node_ids"]) for batch in requests]
        payloads = [rows * features.shape[1] * 2 for rows in sampled_rows]
        save_report(torch, device, args, model="3-layer mean GraphSAGE", dataset="ogbn-products",
                    training_steps=archive["training_steps"], test_accuracy_fp32=archive["test_accuracy_fp32"],
                    preparation_ms=prepare_ms, sym_stats=owner.stats(), measurements=rows,
                    calibration_machine=calibration.machine if calibration else None,
                    sampled_rows=sampled_rows, feature_payload_bytes=payloads,
                    chunk_override_bytes=chunk, staging_budget_bytes=budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("prepare", help="Train and freeze real OGB test neighborhoods")
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--artifact", required=True, type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--batches", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--hidden", type=int, default=256)
    train.add_argument("--threads", type=int, default=8)
    train.add_argument("--seed", type=int, default=2026)
    run = sub.add_parser("benchmark", help="Compare Torch and Sym with the frozen model and trace")
    run.add_argument("--artifact", required=True, type=Path)
    run.add_argument("--schedule", choices=("trace304", "legacy", "whole", "auto"), default="trace304")
    run.add_argument("--staging-mib", type=int, help="Live and retained MiB (9 for trace304, otherwise 32)")
    run.add_argument("--pinning", choices=("pinned", "pageable"), default="pinned")
    run.add_argument("--calibration", type=Path, help="Optional machine .cal for --schedule auto")
    add_options(run)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else benchmark)(args)


if __name__ == "__main__":
    main()
