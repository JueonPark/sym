"""Collect four rotated processes or replay their samples with the standard library."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from .submission import DIAGNOSTICS, SAMPLES, SCRATCH, SHAPES, WARMUPS, measure

CASES = [f'{name}/{path}' for name in SHAPES for path in ('direct', 'prepared')]


def latency(rows, key):
    samples = [sorted(row[key]) for row in rows]
    if any(len(xs) != SAMPLES or any(not math.isfinite(t) or t <= 0 for t in xs) for xs in samples):
        raise ValueError(f'invalid {key} samples')
    return dict(p50=median(median(xs) for xs in samples) / 1000,
                p95=median(xs[math.ceil(.95 * SAMPLES) - 1] for xs in samples) / 1000)


def summarize(runs):
    if len(runs) != len(CASES) or len({r['pid'] for r in runs}) != len(CASES):
        raise ValueError('expected one fresh process per rotation')
    for i, run in enumerate(runs):
        if run['metadata'] != runs[0]['metadata'] or list(run['cases']) != CASES[i:] + CASES[:i]:
            raise ValueError('mixed builds or incomplete rotation')
    summary = {}
    for name in CASES:
        rows = [r['cases'][name] for r in runs]
        if any(r['work'] != rows[0]['work'] for r in rows):
            raise ValueError(f'inconsistent {name} construction counts')
        summary[name] = dict(
            setup_us=median(r['setup_ns'] for r in rows) / 1000,
            bind_us=median(r['bind_ns'] for r in rows) / 1000,
            first_us=median(r['first_ns'] for r in rows) / 1000,
            completed_us=latency(rows, 'completed_ns'), submit_us=latency(rows, 'submit_ns'),
            memory_max_bytes={k: max(r['memory'][k] for r in rows) for k in rows[0]['memory']},
            work=rows[0]['work'])
    return summary


def collect_round(index):
    import torch
    import pyreloc
    import reloc_torch
    from bench.issue264.support import digest

    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    build = Path(pyreloc.__file__).resolve().parents[2]
    src = Path('libreloc/python/reloc_torch')
    for file in src.glob('*.py'):
        if file.read_bytes() != Path(reloc_torch.__file__).with_name(file.name).read_bytes():
            raise ValueError(f'rebuild stale Python module {file}')
    files = [*Path(pyreloc.__file__).parent.glob('*.so'), build / 'libreloc/libreloc_runtime.so',
             Path(os.environ['SYM_OPT']), Path(os.environ['SYM_RELOC_EXPORT'])]
    config = (build / 'CMakeCache.txt').read_text().splitlines()
    keys = ('CMAKE_BUILD_TYPE:', 'CMAKE_CUDA_ARCHITECTURES:', 'RELOC_ENABLE_TORCH_EXT:', 'RELOC_ENABLE_CUDA:')
    metadata = dict(
        revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        build=[line for line in config if line.startswith(keys)], sha256={f.name: digest(f) for f in files},
        platform=platform.platform(), python=platform.python_version(), torch=str(torch.__version__),
        cuda=torch.version.cuda, device=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
        cpu_affinity=sorted(os.sched_getaffinity(0)), warmups=WARMUPS, samples=SAMPLES, diagnostics=DIAGNOSTICS,
        scratch_bytes=SCRATCH, shapes=SHAPES)
    with torch.inference_mode():
        cases = {k: measure(*k.split('/')) for k in CASES[index:] + CASES[:index]}
    return dict(pid=os.getpid(), metadata=metadata, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('collect', 'replay'))
    parser.add_argument('path', type=Path)
    parser.add_argument('--rotation', type=int, choices=range(len(CASES)))
    args = parser.parse_args()
    if args.command == 'collect':
        if args.rotation is not None:
            print(json.dumps(collect_round(args.rotation)))
            return
        if args.path.exists():
            raise FileExistsError(args.path)
        runs = [json.loads(subprocess.check_output([
            sys.executable, '-m', 'bench.issue457.study', 'collect', str(args.path),
            '--rotation', str(i)], text=True)) for i in range(len(CASES))]
        with args.path.open('x') as out:
            json.dump(runs, out, separators=(',', ':'))
            out.write('\n')
    else:
        runs = json.loads(args.path.read_text())
    print(json.dumps(summarize(runs), indent=2))


if __name__ == '__main__':
    main()
