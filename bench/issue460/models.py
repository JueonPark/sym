"""Same E2 math and grouped KV swaps, varying the two-slot weight producer."""
from collections import deque
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys

import torch
from reloc_torch import FastTransfers, FastWeights, PreparedWireWeights
from reloc_torch.fast import KVCacheSwap

from bench.issue263.support import load_artifact


class Window:
    """Use the same release and close schedule for each TransferQueue arm."""

    def __init__(self, submit):
        self.submit = submit

    @contextmanager
    def prefetch(self, groups, *, slots):
        held = deque()

        def batches():
            for names in groups:
                if len(held) == slots:
                    held.popleft().close()
                handle = self.submit(tuple(names))
                held.append(handle)
                yield handle.wait_stream()
                handle.release()
        try:
            yield batches()
        finally:
            while held:
                held.popleft().close()


def run(case, artifact, rotation):
    e2, control = artifact.e2, artifact.controls
    legacy = e2.legacy
    legacy.COMPUTE_DTYPE = 'float16'
    torch.manual_seed(225)
    torch._dynamo.reset()
    with ExitStack() as life:
        model, x, sizes, pairs, oracle = e2.make_model(case, torch.float16)
        names = {id(q): str(i) for i, (q, _) in enumerate(pairs)}
        images = {names[id(q)]: legacy.host_pack(q, s) for q, s in pairs}
        producer = control.TorchProducer(images, lambda q, s: control.fused_dequant(q, s, torch.float16),
                                         torch.float16)
        life.callback(producer.close)
        fast = life.enter_context(FastTransfers(contexts=2, max_scratch_bytes=64 << 20))
        kv = KVCacheSwap(fast, 16, 64, dtype='float16')
        torch_kv = control.TorchKV()
        life.callback(kv.drain)
        life.callback(torch_kv.drain)

        def snapshots(limit):
            owner = life.enter_context(PreparedWireWeights(dtype='float16', max_prepared_groups=limit,
                                       gather_threads=1, max_in_flight=2, max_scratch_bytes=64 << 20))
            for q, s in pairs:
                owner.prepare(names[id(q)], q, s)
            return owner

        direct, cached = snapshots(0), snapshots(16)
        llm = case.startswith('llm')
        layers = model.layers if llm else [e for block in model.experts for e in block]
        keys = legacy.MATRICES if llm else ('w1', 'w2')
        groups = [tuple(names[id(layer[k][0])] for k in keys) for layer in layers]
        bound = {g: life.enter_context(direct.prepare_group(g)) for g in groups}
        loaders = dict(direct=Window(direct.submit), bound=Window(lambda g: bound[g].submit()),
                       named=Window(cached.submit), fast=FastWeights(fast, direct), torch=producer)
        m = legacy.models
        original = (m.decoder_layer, m.embed, m.logits) if llm else (m.route, m.expert, m.combine)
        state = legacy.PathState('inductor', life, dynamic=True)
        paths = {}
        for compute, functions in [('eager', original), ('inductor', tuple(map(state.compile, original)))]:
            for arm, loader in loaders.items():
                swap = control.Swaps(torch_kv if arm == 'torch' else kv, 'grouped')
                paths[compute + '/' + arm] = (e2.gpt_path(model, x, sizes, loader, swap, functions, groups, 'whole')
                                               if llm else e2.moe_path(model, x, loader, functions, names))

        rows = {k: dict(samples=[], max_error=0) for k in paths}
        order = list(paths)
        for i in range(-6, 30):
            if i == 0:
                compiles = state.compiles
            j = (i + rotation) % len(order)
            for key in order[j:] + order[:j]:
                actual, ms = legacy.completed(paths[key])
                err = legacy.check(actual, oracle)
                row = rows[key]
                row['max_error'] = max(row['max_error'], err)
                if i >= 0:
                    row['samples'].append(ms)
                elif i == -6:
                    row['first'] = ms
        assert state.compiles == compiles
        return dict(rows=rows, sizes=sizes, compiles=compiles)


if __name__ == '__main__':
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 64
    torch._inductor.config.emulate_precision_casts = True
    artifact = load_artifact(sys.argv[1])
    result = {}
    with torch.no_grad():
        for case in artifact.e2.CASES:
            print(case, flush=True)
            result[case] = run(case, artifact, int(sys.argv[3]))
            Path(sys.argv[2]).write_text(json.dumps(result))
