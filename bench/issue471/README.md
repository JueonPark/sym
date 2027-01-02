# Two-upload prefetch lowering

[Step 2 of #469](https://github.com/JueonPark/sym/issues/471) exposes
`backend.prefetch_schedules(gm, example_inputs)` for inspection during
inference capture with `RelocBackend(compute_backend="inductor")`.
The query makes no registrations or submissions. The normal backend
continues to use its existing rewrite and current-stream contract.

## Contract

The first variant references the original FX graph. Keep it unchanged
and compile a copy. For a pair of direct, static, same-device uploads the
query checks both the [movement windows](../issue470) and the ordinary
importer's single-node recipes. The two sources must be the only inputs,
used only for their uploads. The first independent compute and the second
upload's first use must begin the respective regions. Each region must
have a live result. An unsupported cut or ambiguous effect leaves only
the original and a rejection reason. A single packed upload stays intact
until consumer analysis and partitioning in #477–#479.

| Host program | Before compute 0 | Between compute 0 and 1 |
|---|---|---|
| `upload.v1/serial` | Launch A on current, wait A | Launch B on current, wait B |
| `upload.v1/lookahead` | Launch A on current, wait A, launch B on copy stream | Wait B on current |

Each host graph has an unbound `schedule_driver`. Its last argument at
every step is the previous effect result, forming a submission dependency
through `finish`. A submission edge orders enqueues. It does not require
the host to wait for GPU completion. Only the original graph and the
two pure compute regions are Inductor inputs. Serial and lookahead share
both regions. AOT cannot move, eliminate or duplicate the external launch
and wait operations. Each region reads only waited values and live
intermediates. The test driver replays the graphs with tensor copies and
poisons released storage to detect premature reuse.

A future driver must satisfy all of these obligations before enabling a
split schedule.

- `ready` checks both sources and all live guards, including pinning,
  storage disjointness, stability through DMA, device and producer readiness.
  Prove each stream can observe its producer, reserve capacity and reject
  before the first launch if any check fails.
- `launch` consumes the source and returns a ticket. A side stream must
  depend on the producer readiness event. Keep the source owner until
  DMA completion. `wait` joins that ticket to the compute stream before
  exposing the destination. A same-stream wait can use FIFO ordering.
- `release` follows the region containing the last possible use through
  aliases. Reuse on a different stream requires a last-reader event.
  Preserve output ownership through `finish`. Drain failures after launch
  without replaying the original.
- Byte counts describe logical upload payloads. Both pinned owners may
  remain live. The destination count follows scheduled release points
  and excludes final results, compute workspace and allocator overhead.
  #472 must check actual live allocations and capabilities. #473 owns
  the stream and event implementation. No split variant is dispatchable yet.

## Reproduce

Use the CUDA-enabled Torch build from the repository root with the build's
Python packages and repository root on `PYTHONPATH`, and the matching
`SYM_OPT` and `SYM_RELOC_EXPORT`. Use a fresh output directory.

```sh
mkdir -p build/471/data
export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 1 2 3; do
    export TORCHINDUCTOR_CACHE_DIR="$PWD/build/471/cache-$i"
    python -m bench.issue471.capture "build/471/data/capture-$i.json"
done
```

The [Wiki artifact](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-471)
contains the graphs, raw samples, compilation breakdown and offline replay.
For each captured BF16 fragment, measure the first query and 50 more
after five warm-ups. The two negative controls only exercise discovery.
For the accepted join, charge compilation of the intact graph, both
distinct region graphs and both recipe requests. Equal recipes can share
an artifact. The runner times compiler calls in that order and checks
the compiled outputs separately. The first compiler call can include
process startup costs shared by later calls. These measurements cover
setup cost only. No asynchronous executor or model speedup is measured.
