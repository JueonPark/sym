# Source regions read by consumers

Call `reloc_torch.analyze_consumer_reads(gm, example_inputs)` on one
inference capture. This optional query leaves the backend untouched.
Reports follow the [#470 upload inventory](../issue470) in FX order.
Each report retains the original upload, source, movement guards and
barrier. A blocked or ambiguous upload carries an exclusion. A graph
effect can fence motion even when every source address is known.

For a read at logical indices `i`, the source element address relative
to the storage base is `offset + sum(i[d] * strides[d])`. The half-open
`span` covers the gaps as well. Never infer a dense copy from span alone.
A single consumer can read multiple operands or the same operand twice.
Overlapping readers are retained individually.

`first_required_read` includes conservative materialization boundaries.
Each `contiguous` or `empty_cat` row records obligations for #478. Reads
beyond it carry the ordered names of those boundaries in `copies`.
The query never removes a copy. The last logical use includes conditional
readers and escapes. A blocked edge ends the known path, so it cannot
justify early release. Inspect the original upload lifetime as well.
Neither a complete coordinate map nor a fake tensor proves live pinning,
producer readiness, disjointness, immutable storage or safe scheduling.

## Full graph measurement

Use the CUDA-enabled build and the same cached model and data as
[the automatic baseline](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-469).
Put the build's Python modules, repository root and directory containing
`common.py` from the [#302 v2 package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-302-Methods#reproduction)
on `PYTHONPATH`. Set `HF_HOME` to the local model cache, `DATA_QWEN` to
SQuAD v2 dev-v2.0.json, and `SYM_OPT` and `SYM_RELOC_EXPORT` to the
matching build tools. Use a new output directory.

```sh
mkdir -p build/477/data
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
for i in 1 2 3; do
    python -m bench.issue477.capture "build/477/data/capture-$i.json"
done
```

For each length the runner captures one static graph with the default
RelocBackend, checks logits and all K/V outputs and strides before and
after inspection, and checks graph and dispatch invariance. It compares
the movement query with the combined movement and consumer query, both
including normalization. Two warm-up pairs precede 20 alternating-order
pairs. Model loading, capture, execution and validation are outside the
timed intervals. The [Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-477)
contains the reports, timings and offline replay.
