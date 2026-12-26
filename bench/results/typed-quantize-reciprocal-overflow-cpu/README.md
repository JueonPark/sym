# Typed quantization reciprocal-overflow CPU conformance

This experiment covers Analysis action D1 and the host portion of ARS REV-7. It binds `s0=4` and three runtime scales `s` to the committed `quantize_channel_transpose_sym.bin` plan. The `[4, 3]` input repeats one FP32 word across each row in the order `+0`, `-0`, `+1`, `-1`. Columns become output rows after transpose.

| Scale word | NumPy FP32 reciprocal word | Output row in NumPy and both native directions |
| --- | --- | --- |
| `0x00000001` | `0x7f800000` | `[-128, -128, 127, -128]` |
| `0x00200000` | `0x7f800000` | `[-128, -128, 127, -128]` |
| `0x00200001` | `0x7f7ffff8` | `[0, 0, 127, -128]` |

The regression checks NumPy recipe replay and both native outputs against literal expected `int8` values. The native calls use host-backed buffers and `policy="original_cpu"`. Both direction labels, `h2d` and `d2h`, reported `placement_reason="forced"`, `implementation="cpu_reference"` and `executed=true`. The existing guard test passed, including rejection of an exactly zero scale. [Regression](../../../libreloc/python/tests/test_typed_conformance.py#L152)

A separate Python process imported the test module's fixture helpers, formed the same inputs by word, ran NumPy replay, and executed both directions. It printed the input words, NumPy reciprocal words, outputs, dispatch fields, and binary hashes. It verified the mapped runtime path through `/proc/self/maps`. The three JSON lines are the probe output. [Observations](observations.jsonl)

## Native build

The base revision was `20ee1e5749d4e739371a2bb586ad2648d5643e09`. The runtime and extensions were built from the designated checkout using its `libreloc/CMakeLists.txt` in a temporary standalone CMake project. The source-only regression was the sole code change. The host was Linux x86-64 WSL2 `6.18.58.1-microsoft-standard-WSL2` on an AMD Ryzen 7 7800X3D with 16 online logical CPUs. The build used GCC 11.4.0, CMake 3.22.1, Ninja 1.10.1, and the existing CPython 3.14.7 environment with NumPy 2.5.3, pytest 9.1.1 and pybind11 3.0.4. CUDA and the optional libtorch extension were disabled. The mapped path and hashes identify the actual binaries. [Observations](observations.jsonl)

Run the following from the Sym worktree root. The recorded `d1_build` was `/tmp/sym-d1-reciprocal-overflow.YMAM2K`. Configure and all 38 build steps succeeded.

```sh
d1_build=$(mktemp -d /tmp/sym-d1-reciprocal-overflow.XXXXXX)
d1_python=/home/jueonpark/sym/build/worktrees/end-to-end-installation/build/packaging-venv/bin/python
cat > "$d1_build/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(sym_d1_cpu LANGUAGES CXX)
enable_testing()
set(SYM_BUILD_TESTS ON)
set(SYM_BUILD_EXAMPLES OFF)
set(SYM_BUILD_PYTHON ON)
add_subdirectory("${SYM_CHECKOUT}/libreloc" libreloc)
CMAKE
cmake -G Ninja -S "$d1_build" -B "$d1_build/build" -DSYM_CHECKOUT="$PWD" \
  -DCMAKE_BUILD_TYPE=Release -DRELOC_ENABLE_CUDA=OFF -DRELOC_ENABLE_TORCH_EXT=OFF \
  -DPython_EXECUTABLE="$d1_python" -Dpybind11_DIR="$("$d1_python" -B -m pybind11 --cmakedir)"
cmake --build "$d1_build/build" --target pyreloc_ext typed_host_test pyreloc_transfer_test -j4
```

## Validation commands

The focused pytest run uses the committed plan and requires no exporter. The wider Torch-free runs used the archived `sym-reloc-export` in the host build tree. That executable reports LLVM 21.1.8 and has SHA-256 `5d50a53d6890e321afbea28617c1281b145ea04b6faa3624355763401ff6042e`. It rejects `--indexed` and both BF16 cast fixtures. The filtered run omits the 19 indexed tests and deselects the two BF16 re-export tests. The log records the exit status of each command. [Validation log](validation.txt)

```sh
export PYTHONPATH="$d1_build/build/python"
"$d1_python" -B -m pytest -p no:cacheprovider -q \
  libreloc/python/tests/test_typed_conformance.py::test_quantize_scale_reciprocal_overflow_cpu \
  libreloc/python/tests/test_typed_conformance.py::test_guards_reject_before_any_dispatch

export SYM_RELOC_EXPORT=/home/jueonpark/sym/build/worktrees/end-to-end-installation/build/native/sym/tools/sym-reloc-export
"$d1_python" -B -m pytest -p no:cacheprovider -q --tb=no \
  libreloc/python/tests --ignore=libreloc/python/tests/torch_frontend
"$d1_python" -B -m pytest -p no:cacheprovider -q -rs \
  libreloc/python/tests --ignore=libreloc/python/tests/torch_frontend \
  --ignore=libreloc/python/tests/test_indexed_plan.py \
  --deselect='libreloc/python/tests/test_typed_conformance.py::test_re_export_is_byte_identical[cast_transpose_bf16]' \
  --deselect='libreloc/python/tests/test_typed_conformance.py::test_re_export_is_byte_identical[widen_bf16_reshape]'

ctest --test-dir "$d1_build/build" --output-on-failure \
  -R '^(reloc-runtime-(mlir-free|no-mlir-includes)|pyreloc-transfer-harness-import)$'
git diff --check
```

The full project configure command below exited 1 at `find_package(MLIR)` because the host lacked `MLIRConfig.cmake` or `mlir-config.cmake` at the configured location. The standalone build therefore covers the current runtime and Python bindings. Compiler build and C++ gtest coverage are unverified in this run.

```sh
cmake -G Ninja -S . -B "$d1_build/full-configure" \
  -DMLIR_DIR=/home/jueonpark/sym/build/llvm-project/build/lib/cmake/mlir
```

These are correctness observations for one symbolic binding and one forced CPU row on this host. Device dispatch and the specification and manuscript reconciliation remain outside this experiment. Pytest runtimes are command durations. This run collected no transfer or application performance measurements.
