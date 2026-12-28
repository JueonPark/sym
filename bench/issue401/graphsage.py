"""Compare indexed GraphSAGE lookup and complete ogbn-products inference with intact Inductor."""
from .graph_study import FX, SAMPLES, WARMUPS, Study, measure

INDEXED = "graphsage.v1/indexed_cpu_reference"
# Batch zero is the matched control. Hold out the next batch and both size extremes.
# Each descriptor gives selected rows and edge tensor bytes.
TRACE = {0: (122177, 2921072), 1: (123686, 3009168), 15: (132936, 3162560), 18: (112961, 2817024)}


class GraphSAGE(Study):
    execution = dict(backend="inductor", fullgraph=True, dynamic=True, threads=8,
                     mode="inference", stream="nondefault", completion="device_synchronized",
                     state="warm", features=100, seeds=256)

    def schedule(self, split):
        batches = (0,) if split == "fit" else TRACE
        return {f"{task}/{i}": TRACE[i] for i in batches for task in ("lookup", "request")}

    def wires(self, name):
        n, edges = self.schedule("test")[name]
        total = n * self.execution["features"] * 2
        if name.startswith("request/"):
            total += edges
        return {FX: total, INDEXED: total}

    def verify(self, name, case, decision):
        super().verify(name, case, decision)
        differences = case["eager_differences"]
        expected = 1 + WARMUPS + SAMPLES if name.startswith("request/") else 0
        if len(differences) != expected or any(
                not 0 <= d["labels"] <= 256 or not 0 <= d["logits"] <= 256*47 for d in differences):
            raise ValueError("invalid eager comparison")

    def verify_rewrite(self, name, path, after, stats):
        count = 1 + WARMUPS + SAMPLES
        rows, _ = self.schedule("test")[name]
        full = name.startswith("request/")
        if (path != INDEXED or after.count("reloc_torch.index_select_transfer.default") != 1
                or (".index_add_(" in after) != full or ("l_edges_.cuda()" in after) != full
                or stats["dispatches"] != {"cpu_reference": count} or stats["fallbacks"]
                or stats["typed_payload_bytes"] != count * rows * self.execution["features"] * 2
                or stats["plan_compiles"] != 1 or stats["replaced_regions"] != 1
                or stats["native_executions"] != count or stats["folded_executions"] != count):
            raise ValueError(f"invalid indexed execution in {name}: {stats}")

    def load(self, artifact):
        import torch
        from bench.real_workloads.graphsage import make_model
        from bench.real_workloads.realesrgan import sha256

        data = torch.load(artifact, map_location="cpu", weights_only=True)
        features = data["features"]
        if (features.shape != (2449029, 100) or features.dtype != torch.float32
                or len(data["trace"]) != 20 or data["classes"] != 47):
            raise ValueError("expected the #298 ogbn-products trace")
        for i, (rows, edge_bytes) in TRACE.items():
            batch = data["trace"][i]
            if (batch["node_ids"].numel() != rows or batch["edges"].nbytes != edge_bytes
                    or batch["seeds"] != self.execution["seeds"]):
                raise ValueError("trace dimensions changed")
        model = make_model(torch, features.size(1), data["hidden"], data["classes"])
        model.load_state_dict(data["weights"])
        model.eval().to(device="cuda:0", dtype=torch.float16)
        return (model, features, data["trace"]), dict(artifact_sha256=sha256(artifact))

    def run(self, name, workload, decision, selection_us, rng):
        import torch
        from bench.issue333.graphsage import lookup

        model, features, trace = workload
        task, index = name.split("/")
        batch = trace[int(index)]
        args = features, batch["node_ids"]

        def request(features, ids, edges, seeds):
            x = lookup(features, ids)
            return model(x, edges.cuda(), seeds)

        if task == "request":
            args += batch["edges"], batch["seeds"]
        outputs, differences = {}, []

        def check(arm, output):
            outputs[arm] = output
            if len(outputs) != 3 + int(decision is not None):
                return
            intact, eager = outputs[FX], outputs["eager"]
            for key in (INDEXED, "auto"):
                if key in outputs:
                    torch.testing.assert_close(outputs[key], intact, check_stride=True, rtol=0, atol=0)
            if task == "lookup":
                torch.testing.assert_close(intact, eager, check_stride=True, rtol=0, atol=0)
            else:
                differences.append(dict(labels=int((intact.argmax(1) != eager.argmax(1)).sum()),
                                        logits=int((~torch.isclose(intact, eager, rtol=.003, atol=.003)).sum())))
            outputs.clear()

        case = measure(request if task == "request" else lookup, args, self.wires(name), decision,
                       selection_us, rng, dynamic=True, make_backend=self.backend,
                       counters=self.counters, check=check)
        return dict(case, eager_differences=differences)


STUDY = GraphSAGE()

if __name__ == "__main__":
    STUDY.main("bench.issue401.graphsage", __doc__)
