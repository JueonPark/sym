# Live row scales on the nonblocking path (#461)

[Binding behavior](../../docs/torch-support.md#per-row-int8-weight-restore-337) ·
[Results, raw JSON, signed comparisons, profiles and offline replay](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-461)

Across eight alternating build pairs, the median paired change in host return
p50 was −29.0% to −22.6% across the eight weight/endpoint cases. Completed
p50 improved in all 64 comparisons. Intact Inductor still completed these
cases faster at p50. This study leaves graph selection unchanged.

## Reproduction

Use the Release CUDA runtime with the Torch extension and the same compiler
tools for both sides. Run this checkout's harness against the Python packages
from `736a1f4` (before) and this PR (after). Point `PYTHONPATH` and
`LD_LIBRARY_PATH` at each build's `python` and `libreloc` directories.
Set `SYM_OPT` and `SYM_RELOC_EXPORT` to the compiler executables. Use the
[CogVideoX-2B transformer checkpoint from #424](../issue401/ROW_SCALE.md).
The runner checks the SHA-256 before reading block zero.

Run a fresh process for each side of pairs 0–7. Alternate which build runs
first. Each pair uses the same random seed, activations, weight order and
within-block ordering on both sides.

```sh
python -m bench.issue461.rows "$checkpoint" "$out/$side$i.json" "$i"
```

Profile separately once per side with the same pair-zero inputs.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o "$out/$side" python -m bench.issue461.rows "$checkpoint" "$out/$side-traced.json" 0 --trace
```

The Wiki includes the additional FX probe for value changes and fallback
conditions, the SQLite extractor and the CPU-only replay scripts. The timed
graphs use a ready nondefault stream. Each request starts drained, with the
preceding completed group retired outside timing on both builds.
