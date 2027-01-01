# Reusable wire groups (#460)

[Usage and lifetime](../../docs/prepared-wire-weights.md#reusing-an-ordered-group) ·
[Measurements, eight paired builds, trace and raw samples](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-460)

Against direct submission on `6ad2d31`, explicit binding reduced median
completed group latency by 29.1% for Small and 16.3% for Decode. Both are
weight uploads. In the separate model runs, Inductor prefill and four-token
generation p50 fell 11.0% and 6.1% against the same build's one-shot path.
FastWeights still completed both model workloads faster. Sparse MoE with
Inductor showed a 3.9% p95 increase against one-shot submission.

## Reproduce

Use Release CUDA builds with the Torch extension. Select one build's
`python` and `libreloc` directories on `PYTHONPATH` and `LD_LIBRARY_PATH`,
respectively. Set `SYM_OPT` and `SYM_RELOC_EXPORT` to the compiler tools.
Run the same scripts from this checkout for both builds. Alternate the
order of the builds across eight fresh process pairs (`i` from 0 to 7).

```sh
python -m bench.issue460.weights "$out/$side$i.json" --rotate "$i"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
  -o "$out/$side" python -m bench.issue460.weights "$out/$side.json" --trace
```

Run the trace once per build separately. For the model comparison select
the new build and set `e2` to the extracted `sym_experiments_261104`
directory from the [E2 archive](https://github.com/JueonPark/sym/wiki/Artifacts).
The #263 loader verifies the model sources and native control helper.
Use a matching Python and Torch ABI. Run each round in a fresh process.

```sh
for i in 0 1 2; do
    python -m bench.issue460.models "$e2" "$out/model$i.json" "$i"
done
```

The Wiki archive includes the trace extractor, the Python replay script,
the raw data and all signed comparisons. Replay requires only Python.
