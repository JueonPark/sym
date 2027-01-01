"""Isolate native binder costs with the #457 inputs and preallocated outputs."""
import json
import subprocess
import sys
from timeit import Timer

import torch
from pyreloc import _pyreloc_torch as bridge
from reloc_torch import PreparedWireWeights

from bench.issue457.submission import SHAPES


def measure(shapes):
    rng = torch.Generator().manual_seed(264)
    with PreparedWireWeights(dtype='float16', max_in_flight=1, gather_threads=1) as weights:
        names = [str(i) for i in range(len(shapes))]
        for name, shape in zip(names, shapes, strict=True):
            codes = torch.randint(-127, 128, shape, dtype=torch.int8, generator=rng)
            weights.prepare(name, codes, torch.linspace(.001, .01, shape[1]))
        # Obtain caller-owned, prepacked copies outside every timer.
        entries = weights.fast_entries(names)
        sources = tuple(src for _, src in entries)
        outputs = [torch.empty_like(src, device='cuda', dtype=torch.float16) for src in sources]
        members = [(template, 'h2d', 'int8', 'float16', tuple(src.shape), tuple(src.stride()), -1,
                    tuple(out.shape), tuple(out.stride()), out.device.index)
                   for (template, src), out in zip(entries, outputs, strict=True)]
        binder = bridge.PreparedTensorGroup(members)
        slot = binder.prepare(sources, outputs)
        torch.cuda.synchronize()

        def first():
            return bridge.PreparedTensorGroup(members).prepare(sources, outputs)

        def second():
            return binder.prepare(sources, outputs)

        def rebind():
            binder.rebind(slot, sources, outputs)

        def register():
            return bridge.PreparedTensorGroup(members)

        result = {}
        for fn in (register, first, second, rebind):
            timer = Timer(fn)
            timer.timeit(50)
            result[fn.__name__] = [round(t * 1e9 / 200) for t in timer.repeat(21, 200)]
        if binder.stats()['rebinds'] != 4250 or binder.stats()['group_constructions'] != 4251:
            raise ValueError('unexpected native counts')
        return result


if __name__ == '__main__':
    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    names = list(SHAPES)
    if int(sys.argv[1]) % 2:
        names.reverse()
    with torch.inference_mode():
        print(json.dumps(dict(revision=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip(),
            ns={name: measure(SHAPES[name]) for name in names})))
