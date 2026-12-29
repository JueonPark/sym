# Indexed H2D in compiled GraphSAGE

[#435](https://github.com/JueonPark/sym/issues/435) completes the scheduling
experiment for [#428](https://github.com/JueonPark/sym/issues/428).
On the local Ryzen 7 7800X3D and RTX 4070 Ti SUPER, automatic scheduling
consistently beat intact Inductor on the four largest fresh requests
in both staging modes. None of the four original confirmation batches
qualified for a full-request switch.
Use [the opt-in policy](../../docs/torch-support.md#scheduling-blocking-indexed-h2d-transfers)
to reproduce the Sym arm. Graph admission stays unchanged.

## Primary comparison

Eight threads, 32 MiB of live and retained typed staging per Sym owner.
Each cell in ms is the median of 20 original batch statistics. P95 uses
nearest rank within a batch, the maximum of seven screening blocks.
The fixed control requests two 8 MiB slots.

| Execution | Staging | Endpoint | Intact p50 | Legacy p50 | Auto p50 | Fixed p50 | Intact p95 | Auto p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Prepared | Pinned | Lookup | 4.716 | 6.057 | 4.201 | 3.974 | 5.596 | 4.582 |
| Prepared | Pinned | Request | 8.611 | 10.932 | 8.501 | 8.288 | 10.066 | 9.234 |
| Ordinary | Pinned | Lookup | 4.469 | 6.102 | 4.248 | 3.854 | 5.474 | 4.652 |
| Ordinary | Pinned | Request | 8.872 | 10.811 | 8.536 | 8.624 | 10.106 | 9.598 |
| Prepared | Pageable | Lookup | 4.736 | 7.115 | 5.486 | 5.288 | 6.161 | 6.512 |
| Prepared | Pageable | Request | 8.998 | 11.832 | 9.882 | 9.972 | 9.931 | 11.071 |
| Ordinary | Pageable | Lookup | 4.699 | 7.140 | 5.282 | 5.306 | 5.520 | 5.990 |
| Ordinary | Pageable | Request | 9.095 | 12.170 | 10.189 | 9.843 | 10.495 | 11.281 |

Prepared pinned auto took a median 6.2 µs to select during lookup and
5.8 µs during requests, included in latency. Its median per-batch regret
against the fastest eligible Sym control was 5.6% and 3.1%, respectively.
The controls include legacy, whole and 1/2/4/8 MiB targets with one or
two buffers. The fastest control is an after-the-fact lower bound for
that measured set. Controls which reduce to whole are counted once.

## Independent confirmation

For each endpoint and staging mode, three new processes each measured
15 randomized blocks after three warm-ups. Each used batches 0, 1, 15
and 18 and 11 fresh neighborhoods from a disjoint set of seeds, at
32 MiB, prepared, eight threads. Each process tried the same controls
without refitting. A win requires correct outputs, a majority of paired
wins and at least 5% lower median in **every** process. P95 stayed within
5% of intact in all qualifying comparisons. At 15 samples p95 is the
maximum. This is a robustness check on one machine.

| Endpoint | Staging | Auto wins / 15 | Original batches | Fresh seed counts |
|---|---|---:|---|---|
| Lookup | Pinned | 7 | 0, 1 | 512, 1,024, 1,536, 2,048, 4,096 |
| Lookup | Pageable | 4 | None | 1,024, 1,536, 2,048, 4,096 |
| Request | Pinned | 4 | None | 1,024, 1,536, 2,048, 4,096 |
| Request | Pageable | 5 | None | 512, 1,024, 1,536, 2,048, 4,096 |

The two-slot 8 MiB control also qualified on pinned lookup batches 15
and 18. This gives 22 distinct winning settings across all arms, including
nine completed requests. Legacy Sym itself qualified in 15 settings,
so large-input gains over Inductor cannot all be attributed to selection.
All 9,348 native confirmation calls completed without fallback. Labels
and tolerances matched intact. The eager comparison remains diagnostic.

| Fresh seeds | Pinned intact / auto p50 | Pinned intact / auto p95 | Pageable intact / auto p50 | Pageable intact / auto p95 |
|---|---:|---:|---:|---:|
| 512 | 21.24 / 16.20 | 23.67 / 18.07 | 21.70 / 18.35 | 24.54 / 19.85 |
| 1,024 | 37.62 / 29.00 | 41.92 / 30.82 | 37.33 / 32.72 | 39.89 / 34.34 |
| 1,536 | 51.69 / 38.26 | 58.06 / 39.98 | 50.29 / 42.57 | 53.72 / 44.97 |
| 2,048 | 62.90 / 45.24 | 66.75 / 48.52 | 62.78 / 52.02 | 68.67 / 56.17 |
| 4,096 | 92.77 / 66.91 | 100.64 / 70.64 | 94.56 / 79.02 | 102.75 / 81.41 |

Request times in ms are medians of process statistics. The pinned
512-seed case missed the gate. Its improvements were 24.4%, 23.3% and
2.7%. In the third process the intact median fell to 16.57 ms while auto
remained near 16.13 ms. Never use the aggregate alone to promote a case.

## Staging budgets

For batches 0, 1, 15 and 18, pinned auto uses two 1 MiB slots at a 4 MiB
cap, two 2 MiB slots at 8 MiB and two 4 MiB slots from 9 MiB up. Worker
dispatch and copy counts fall from 24 to 12 to 6 on batch 0. Buffer growth
and rounding explain why 8 MiB cannot hold two 4 MiB targets. Probes and
real scratch share admission. An excluded control can bind its indices
before admission rejects it. The collector checks for zero extra copies
and zero extra native completions in that case.

Both 32 and 64 MiB retain 27 MiB of pinned storage once the 1,024-seed
batch has grown a second pair of slots. Subsequent alternating sizes reuse
those four allocations. Pageable auto changes at 512 seeds. The 32 MiB
cap reuses 26.25 MiB for six copies. The 64 MiB cap admits a single copy
and retains 48 MiB, evicting the old block. Prepared request medians were
18.14 and 20.20 ms, respectively, in separate screening runs. At 64 MiB
the paired two-slot 8 MiB control took 18.68 ms. More capacity permits a
different schedule and offers no latency guarantee.

## Search and correctness

The screen covered 788 combinations of endpoint, input, staging, execution,
worker count and budget. The table counts cases where a completed median
beat the paired intact graph. Multiple arms on the same input share a
baseline. Picking the minimum after timing biases the best-arm counts.

| Endpoint | Cases | Auto wins | Any Sym win | Winning arms / comparisons |
|---|---:|---:|---:|---:|
| Lookup | 394 | 167 | 201 | 995 / 3,223 |
| Completed request | 394 | 135 | 175 | 735 / 3,223 |

- The primary run crosses both endpoints, both pinning modes and both FX
  execution modes with 20 original batches and eight fresh ones. Other
  budgets use batches 0, 1, 15 and 18 and the eight fresh batches.
- Three extra worker counts (1, 4 and 16) use prepared pinned execution
  at 32 MiB. Auto won 15, 14 and 12 of the 24 cases, respectively.
  Additional 1,536, 2,048 and 4,096-seed inputs extend the eight-thread
  screen to 964,167 selected rows. The largest inputs also include a
  fixed 16 MiB one-slot control.
- The screen checked 49,698 successful native calls including first
  calls and warm-ups. Every successful call bound and executed the
  indexed region once, with no fallback. The measured graph retains
  the edge upload and FP32 aggregation. Lookup checks exact FP16 bits
  and strides. Request checks match the intact graph's labels and
  0.003 absolute and relative logit tolerances. Repeated intact calls
  can differ at the bit level. Eager is a separate diagnostic. On
  original batch 19 it disagreed with intact Inductor on one label and
  on the 4,096-seed screening batch it disagreed on three.
- First completed calls on batch 0, across the four primary groups per
  endpoint, took 79–100 ms for auto lookup and 551–580 ms for auto
  requests. Intact ranges were 35–657 and 162–918 ms. Compilation
  caches may persist and intact ran first. Avoid inferring a break-even
  reuse horizon from these setup times.

## Why the curves cross

A separate Nsight run recorded 640 synchronized ranges. Medians in ms
below come from five profiled requests each. First measures range start
to first feature H2D activity, including preparation and queueing.
Active is the union of feature H2D intervals. Gaps measure time between
them. The edge copy is separate. These statistics describe the profiler
run only and are not additive.

| Batch | Arm | Copies | First | Active | Gaps | Edge |
|---|---|---:|---:|---:|---:|---:|
| 0 | Intact | 1 | 3.654 | 2.929 | 0 | 0.229 |
| 0 | Pinned legacy | 24 | 1.201 | 1.033 | 4.919 | 0.212 |
| 0 | Pinned auto | 6 | 1.781 | 1.028 | 1.924 | 0.222 |
| 0 | Pinned 8 MiB × 2 | 3 | 1.990 | 1.011 | 1.391 | 0.228 |
| 4 seeds | Intact | 1 | 0.328 | 0.017 | 0 | 0.003 |
| 4 seeds | Pinned auto | 3 | 0.629 | 0.021 | 0.065 | 0.006 |
| 1,024 seeds | Intact | 1 | 13.484 | 6.168 | 0 | 1.070 |
| 1,024 seeds | Pinned auto | 10 | 4.406 | 3.265 | 6.757 | 0.804 |

The generated `cpp_fused__to_copy_index_select_0` kernel already gathers
and converts to half in one vectorized CPU loop, then uploads one FP16
buffer. Sym also fuses these operations. The opportunity is to start the
first upload earlier and use pinned staging without losing the lead in
gaps. Small transfers save too little copy time to cover the extra host
work. On batch 0, reducing gaps explains the improvement over legacy
even though active copy time barely changes. The 1,024-seed case has
room for both an earlier start and a shorter active transfer. Every
profiled request issued 19 downstream GPU kernels. No measured range
contained D2H. The profiles cannot isolate individual host costs such as
index validation or attribute every stall to the scheduler.

## Recommendations

- For [#431](https://github.com/JueonPark/sym/issues/431), price the
  intact fused host loop, live index binding, first submission, observed
  pinning, producer throughput, serialized copy time and gaps. Account
  for retained capacities and amortize setup over an explicit horizon.
  Avoid adding overlapping work twice.
- For [#423](https://github.com/JueonPark/sym/issues/423), retain intact
  FX for small inputs and uncertain original-size requests. Compare the
  two-slot 8 MiB control for isolated pinned lookup. Price auto and
  legacy alongside intact for larger neighborhoods in shadow. A seed
  count describes this sample only. Use actual wire sizes, CPU resources,
  staging and consumer context when generalizing.
- Keep routing opt-in. This study cannot establish a universal threshold,
  transfer gains on another machine or asynchronous overlap across requests.

## Reproduce

Use [the measured sources](https://github.com/JueonPark/sym/tree/b093bd72b78b560fa34db37ed12ee8900d0180b5/bench/issue428)
with CUDA Sym and its native Torch bridge. Set `PY` to your Python executable,
`archive` to the frozen [#298 model and trace](../real_workloads/README.md),
`graph` to the processed ogbn_products directory and `out` to a new directory.
Run from the source root with Nsight Systems on PATH for the profile step.

```sh
for phase in sample requests budgets lookups large workers confirm profile; do
  bash bench/issue428/run.sh "$out" "$archive" "$graph" "$phase"
done
python3 bench/issue428/replay.py "$out" "$out/replay"
```

The workload uses 100 FP32 features narrowed to FP16 on the host. The
request includes the unchanged edge upload and three GraphSAGE layers.
All measured calls use a nondefault CUDA stream, dynamic fullgraph
Inductor and device synchronization. Each arm has its own owner. The
typed budget excludes the model, Torch allocations, indices and intact
Inductor's host intermediates. There is no inter-request overlap.

Use the [Wiki package](https://github.com/JueonPark/sym/wiki/Artifacts-Issue-401#issue-435-graphsage-version-1)
for standard-library CPU replay, raw paired samples and separate profiler
ranges. Run the included `replay.py` on its extracted directory to reproduce
`timings.csv`, `confirmed.csv` and `profiles.csv`. The package README describes
the schema, negative results, setup measurements, counters and checks.

Archive SHA-256
`fecad0e5489810bd51d245f46e1d489f887e0849c1d11accced38e73efb231cb`.
