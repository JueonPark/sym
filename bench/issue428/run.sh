#!/usr/bin/env bash
# Use the CUDA-enabled Python with the built Sym runtime on PYTHONPATH.
set -euo pipefail
out=$1
archive=$2
root=$3
phase=$4
python_bin=${PY:-python3}
mkdir -p "$out"
fresh="$out/fresh.pt"

measure() {
    local name=$1 threads=$2
    shift 2
    OMP_NUM_THREADS=$threads "$python_bin" -m bench.issue428.collect \
        --archive "$archive" --fresh "$fresh" --output "$out/$name.jsonl" --threads "$threads" "$@"
}

case "$phase" in
    sample)
        "$python_bin" -m bench.issue428.sample --archive "$archive" --root "$root" --output "$fresh"
        ;;
    requests)
        measure requests 8 --tasks request --budgets 32
        ;;
    lookups)
        measure lookups 8 --tasks lookup --budgets 32
        ;;
    budgets)
        measure budgets 8 --budgets 4 8 9 18 64 --rounds 5
        ;;
    workers)
        for threads in 1 4 16; do
            measure "worker-$threads" "$threads" --prepared 1 --pins pinned --budgets 32 \
                --arms legacy auto whole 2x2 4x2 8x2 --rounds 5 \
                --batches 0 1 15 18 explore-4 explore-1024 explore-16 explore-512 explore-32 \
                          explore-256 explore-64 explore-128
        done
        ;;
    large)
        fresh="$out/large.pt"
        "$python_bin" -m bench.issue428.sample --archive "$archive" --root "$root" --output "$fresh" --large
        measure large 8 --prepared 1 --budgets 32 --arms legacy auto 2x2 4x2 8x2 16x1 \
            --rounds 5 --batches explore-1536 explore-4096 explore-2048
        ;;
    confirm)
        fresh="$out/large.pt"
        for i in 1 2 3; do
            measure "confirm-$i" 8 --prepared 1 --budgets 32 --arms legacy auto 8x2 \
                --seed "$((435 + i))" --rounds 15 --warmup 3 --split confirm \
                --batches 0 1 15 18 confirm-4 confirm-1024 confirm-16 confirm-512 confirm-32 \
                          confirm-256 confirm-64 confirm-128 confirm-1536 confirm-4096 confirm-2048
        done
        ;;
    profile)
        for pin in pinned pageable; do
            name="$out/profile-$pin"
            OMP_NUM_THREADS=8 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
                --export=sqlite -o "$name" "$python_bin" -m bench.issue428.collect \
                --archive "$archive" --fresh "$fresh" --output "$name.jsonl" --prepared 1 \
                --budgets 32 --pins "$pin" --arms legacy auto whole 4x2 8x2 --rounds 5 \
                --batches 0 15 explore-4 explore-1024 explore-128 explore-512 --profile
            "$python_bin" -m bench.issue428.extract "$name.sqlite" > "$name.json"
        done
        ;;
    *) echo "Unknown phase $phase" >&2; exit 1 ;;
esac
