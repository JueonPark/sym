"""Frozen local pilot design for #406. Split before launching workers."""
from itertools import product

ROUNDS = 7
SAMPLES = 9
SEED = 406
OPTIONS = dict(backend="inductor", fullgraph=True, dynamic=False)
EXECUTION = dict(options=OPTIONS, stream="nondefault", mode="inference", overlap="none",
                 input="resident_dense_fp16", output="fresh_pageable_uint8",
                 staging="ephemeral", retained_bytes=0, parameter_bytes=0, buffers=1,
                 completion="blocking_synchronized", load="single_worker")
# The middle pair straddles the 1 MiB FP32 allocation boundary.
SPLITS = {
    "fit": [((3, 32, 32), 8), ((3, 256, 341), 8), ((3, 256, 342), 8), ((3, 1088, 1920), 8)],
    "validation": [((3, 384, 640), 8), ((3, 256, 342), 4)],
    "test": [((3, 64, 64), 8), ((3, 1024, 1920), 2)],
}


def round_seed(split, index):
    return SEED + index + {"fit": 0, "validation": ROUNDS, "test": 2 * ROUNDS}[split]


def cases(split):
    if split not in SPLITS:
        raise ValueError("unknown D2H split")
    for (shape, threads), scale, original in product(SPLITS[split], (127, 255), (0, 5)):
        yield shape, scale, original, threads
