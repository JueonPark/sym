"""Completed DETR padded stack and matched detection requests on COCO val2017."""
from functools import partial
import hashlib
from types import SimpleNamespace

from .graph_study import FX, WARMUPS, Study, measure

SEPARATE = "detr.v1/separate_transfers"
STACK = "detr.v1/stack_transfer"
REVISION = "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
# First three pairs in the #338 aspect-ratio ordering, after preprocessing.
PAIRS = {0: ((42102, 298251), (1333, 512), (331, 1333)),
         1: ((452515, 205333), (1333, 597), (342, 1333)),
         2: ((342971, 449661), (1333, 598), (352, 1333))}


class DETR(Study):
    staging_limit = None
    timer = None
    samples = 20
    execution = dict(backend="inductor", dynamic=False, fullgraph=True, mode="inference",
                     consumer="eager_detr", stream="nondefault", pinning="pageable",
                     threads=8, completion="device_synchronized", state="warm", blocks=samples)
    counters = Study.counters + ("staging_decisions", "staging_bytes")

    def schedule(self, split):
        pairs = (0,) if split == "fit" else PAIRS
        return {f"{endpoint}/{i}": PAIRS[i] for i in pairs for endpoint in ("pixels", "request")}

    def wires(self, name):
        _, (h1, w1), (h2, w2) = self.schedule("test")[name]
        source = (h1*w1 + h2*w2)*3*4
        batch = 2*max(h1, h2)*max(w1, w2)*3*4
        return {FX: source, SEPARATE: batch, STACK: batch}

    def verify_graph(self, name, path, after, stats):
        calls = 1 + WARMUPS + self.samples
        regions = 1 if path == STACK else 2
        # Equal-sized, separately dispatched images share a compiled recipe.
        plans = 1 if path == STACK else len(set(self.schedule("test")[name][1:]))
        if (after.count("reloc_torch.stack_transfer.default") != int(path == STACK)
                or after.count("reloc_torch.transfer.default") != 2*int(path == SEPARATE)
                or after.count("torch.stack(") != int(path == SEPARATE)
                or stats["replaced_regions"] != regions or stats["plan_compiles"] != plans
                or stats["native_executions"] != calls*regions or stats["folded_executions"] != calls*regions
                or stats["fallbacks"]):
            raise ValueError(f"unexpected DETR stack execution in {name}: {stats}")

    def verify_rewrite(self, name, path, after, stats):
        self.verify_graph(name, path, after, stats)
        calls = 1 + WARMUPS + self.samples
        if (stats["staging_bytes"] != calls*self.wires(name)[path]
                or stats["staging_decisions"] != {"pageable:unconfigured_threshold": 2*calls}):
            raise ValueError(f"unexpected DETR stack execution in {name}: {stats}")

    def backend(self, path, *, stack_h2d="staged"):
        from reloc_torch import RelocBackend, TransferResources
        from reloc_torch.fx_import import import_graph

        limit = self.staging_limit
        resources = (TransferResources(max_retained_bytes=limit, max_live_staging_bytes=limit)
                     if limit is not None else None)

        class Observed(RelocBackend):
            staging_bytes = 0

            def stats(self):
                return dict(super().stats(), staging_bytes=self.staging_bytes)

            def close(self):
                try:
                    super().close()
                finally:
                    if resources is not None:
                        resources.close()

        options = {"transfer_resources": resources} if resources is not None else {}
        backend = Observed(compute_backend="inductor", importer=partial(import_graph, fold_stacks=path == STACK),
                           stack_h2d=stack_h2d, **options)
        record = backend.diagnostics.record_staging

        def observe(rows):
            backend.staging_bytes += sum(r["wire_bytes"] for r in rows)
            record(rows)
        backend.diagnostics.record_staging = observe
        return backend

    def load(self, assets):
        import torch
        import transformers
        import torchvision
        from transformers import AutoImageProcessor, DetrForObjectDetection
        from bench.real_workloads.detr import MODEL, load_requests

        processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        model, info = DetrForObjectDetection.from_pretrained(
            MODEL, revision=REVISION, use_pretrained_backbone=False, output_loading_info=True)
        if (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]
                or any(not k.endswith("num_batches_tracked") for k in info["unexpected_keys"])):
            raise ValueError(f"unexpected DETR checkpoint mismatch: {info}")
        args = SimpleNamespace(images=assets/"val2017", batches=len(PAIRS),
                               annotations=assets/"annotations/instances_val2017.json")
        batches = load_requests(torch, processor, args, torch.device("cuda:0"))
        hashes = []
        for i, b in enumerate(batches):
            if (b.ids, *(tuple(x.shape[1:]) for x in b.images)) != PAIRS[i]:
                raise ValueError("changed image pair or preprocessing")
            for image in b.images:
                if image.shape[0] != 3 or image.dtype != torch.float32 or image.is_pinned():
                    raise ValueError("unexpected source format")
                hashes.append(hashlib.sha256(image.numpy().tobytes()).hexdigest())
        return (model.eval().cuda(), batches), dict(model=MODEL, revision=REVISION, pixels=hashes,
                                                   transformers=transformers.__version__,
                                                   torchvision=torchvision.__version__)

    def run(self, name, workload, decision, selection_us, rng, *, trace=False):
        import torch
        from bench.issue333.padded_stack import pixels

        model, batches = workload
        task, index = name.split("/")
        batch = batches[int(index)]
        mask = batch.mask.clone()
        expected = pixels(*batch.images)

        def detect(x):
            result = model(pixel_values=x, pixel_mask=batch.mask)
            return x, result.logits, result.pred_boxes

        reference = detect(expected) if task == "request" else None

        def check(arm, result):
            actual = result[0] if reference is not None else result
            torch.testing.assert_close(actual, expected, check_stride=True, rtol=0, atol=0)
            if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                raise ValueError(f"pixel bits changed in {arm}")
            if reference is not None:
                torch.testing.assert_close(result[1:], reference[1:], rtol=1e-4, atol=1e-4)
                if not torch.equal(mask, batch.mask):
                    raise ValueError(f"mask changed in {arm}")

        return measure(pixels, batch.images, self.wires(name), decision, selection_us, rng,
                       dynamic=False, make_backend=self.backend, counters=self.counters, check=check,
                       consumer=detect if reference is not None else None, blocks=self.samples, timer=self.timer,
                       trace_prefix=f"430:{name}" if trace else None)


STUDY = DETR()

if __name__ == "__main__":
    STUDY.main("bench.issue401.detr", __doc__)
