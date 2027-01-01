# FX upload movement analysis

[Step 1 of #469](https://github.com/JueonPark/sym/issues/470) inventories
possible earlier launch positions for direct nonblocking CPU → CUDA uploads
inside one inference graph. It leaves the graph, backend policy and runtime
unchanged. Call it explicitly during capture.

```python
from reloc_torch import analyze_uploads

def inspect(gm, example_inputs):
    report = analyze_uploads(gm, example_inputs)
    print(report.original_order)
    for row in report.uploads:
        print(row.source, row.upload, row.earliest_before, row.first_consumer,
              row.last_use, row.escapes, row.reason, row.barrier)
    return gm.forward
```

Use `torch.compile(fn, backend=inspect, fullgraph=True, dynamic=False)` with
inference inputs. FX names identify nodes within the captured graph. Normal
Dynamo graph breaks produce separate graphs. Never combine their windows.

## Reading a window

The original order always remains available. The analysis uses #402's
static, dense, zero-offset upload recipe checks on normalized metadata.
It records blocking and indirect CPU → CUDA sites as exclusions. Sites
without enough source or destination metadata to establish the direction
are outside the inventory. Unknown effects, mutation and explicit
synchronization conservatively block motion throughout a graph.

For an eligible upload, `earliest_before` names the first independent
same-device compute in the interval after the source and previous upload
and before the original copy. Device provenance starts at accepted uploads.
Only a small set of pure operations can establish a window. The first
consumer bounds the wait. Uses through potential views extend the last
use, including returned aliases. Escaping storage stays ineligible.
An absent window carries a reason. No timing or profitability decision
enters the analysis.

Every window is conditional. Revalidate live source layout, pinned memory,
disjoint storage, device and stream. Prove the source is ready at the
earlier position and stays immutable through DMA, including through
aliases. Preserve the caller's stream ordering and retain storage through
completion. A fake tensor alone cannot establish these facts.

The report is independent of dispatch eligibility. The ordinary importer
can exclude an upload after an operation it cannot normalize, even when
the analysis recognizes a pure compute target. Future lowering must prove
the whole region safe before using it. The current importer and #402
executor retain their existing contracts.

## Reproduce

Use the project's CUDA-enabled Torch build and put the repository root
and build's Python packages on `PYTHONPATH`. From the root, run

```sh
mkdir -p build/issue470
for i in 1 2 3; do
    python -m bench.issue470.capture "build/issue470/capture-$i.json"
done
```

The runner captures four isolated BF16 fragments with synthetic input
values, checks output values and strides against eager execution and
records the actual FX code, importer results and movement windows. It times
the standalone CPU analysis including normalization after one consistency
check and five warm-ups. Capture and GPU execution are outside the timer.
Full-model latency and transfer speedups remain unmeasured here.

The GPT fragment follows the [four-layer Torch restore](../beat_torch/compare.py).
The Qwen fragment follows the [packed restore](../real_workloads/qwen.py)
through unbind, before constructing the cache object. Neither fragment
moves layer computation into the restore. The
[Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-470)
contains per-call timings, captured fragments and offline replay.
