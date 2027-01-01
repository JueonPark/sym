# libreloc: the standalone plan-execution runtime (P2, issue #40).
#
# MLIR-free by contract: this target must never appear in the same
# link line as MLIR/LLVM libraries. The root CMake's global
# include_directories(${MLIR_INCLUDE_DIRS}) pollution is include-path
# only and tolerated for v0 (issue #41); the acceptance check — the
# reloc-runtime-mlir-free CTest test and the CI assertion step — is on
# the link interface of the built shared object.
option(RELOC_ENABLE_CUDA "Build libreloc's CUDA backend (requires the CUDA toolkit)" OFF)
option(RELOC_ENABLE_NVTX "Annotate native H2D gather/typed work for profiling (CUDA builds only)" OFF)
if(RELOC_ENABLE_NVTX AND NOT RELOC_ENABLE_CUDA)
  message(FATAL_ERROR "RELOC_ENABLE_NVTX requires RELOC_ENABLE_CUDA")
endif()

add_library(reloc_runtime SHARED
  src/Version.cpp
  src/Ablation.cpp
  src/Decode.cpp
  src/Window.cpp
  src/TypedValue.cpp
  src/TypedExecute.cpp
  src/TypedKernels.cpp
  src/TypedStageKernels.cpp
  src/Dispatch.cpp
  src/DispatchResources.cpp
  src/IndexedSchedule.cpp
  src/IndexedSelection.cpp
  src/DispatchResourcePool.cpp
  src/Bind.cpp
  src/bind/Tensor.cpp
  src/bind/Placement.cpp
  src/bind/DispatchGroup.cpp
  src/runtime/Storage.cpp
  src/runtime/Placement.cpp
  src/runtime/DispatchGroup.cpp
  src/Execute.cpp
  src/Transpose.cpp
  src/CopyRun.cpp
  src/HostBackend.cpp
  src/PinnedBufferPool.cpp
  src/ChunkSchedule.cpp
  src/GatherPool.cpp
  src/Pipeline.cpp
  src/Transfer.cpp
  src/TransferResources.cpp
  src/TransferResourcePolicy.cpp
  src/TransferResourceCache.cpp
  src/Prefold.cpp
  src/CostModel.cpp
  src/CostEvaluator.cpp
  src/D2HCandidates.cpp
  quant/Quant.cpp
)

target_compile_features(reloc_runtime PUBLIC cxx_std_17)

# Ordered stage specialization must not contract or reassociate arithmetic.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/TypedStageKernels.cpp PROPERTIES
    COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
elseif(MSVC)
  set_source_files_properties(src/TypedStageKernels.cpp PROPERTIES
    COMPILE_OPTIONS "/fp:strict")
endif()

target_include_directories(reloc_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# R0.1 SIMD variants (issue #74): per-TU ISA flags + runtime dispatch via
# __builtin_cpu_supports, so the shared object runs on any x86-64 host
# (the 2080 Ti box's CPU may be AVX2-only). Non-x86 builds get scalar only.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(reloc_runtime PRIVATE
    quant/QuantAVX2.cpp
    quant/QuantAVX512.cpp
  )
  set_source_files_properties(quant/QuantAVX2.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(quant/QuantAVX512.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw")
  target_compile_definitions(reloc_runtime PRIVATE RELOC_QUANT_HAVE_X86_SIMD=1)
endif()

if(RELOC_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(reloc_runtime PUBLIC RELOC_ENABLE_CUDA=1)
  target_sources(reloc_runtime PRIVATE
    cuda/CudaBackend.cu
    cuda/CudaKernels.cu
  )
  set_source_files_properties(cuda/CudaBackend.cu PROPERTIES LANGUAGE CUDA)
  set_source_files_properties(cuda/CudaKernels.cu PROPERTIES LANGUAGE CUDA)
  # R0.2 (issue #75): fatbin for Turing (the 2080 Ti box, M0) and Ada (the
  # dev box). sm_75 is compile-proof until M0 lands.
  set_target_properties(reloc_runtime PROPERTIES CUDA_ARCHITECTURES "75;89")
  target_link_libraries(reloc_runtime PRIVATE CUDA::cudart)
  if(RELOC_ENABLE_NVTX)
    target_compile_definitions(reloc_runtime PRIVATE RELOC_ENABLE_NVTX=1)
    target_link_libraries(reloc_runtime PRIVATE CUDA::nvtx3)
  endif()
endif()

if(SYM_BUILD_TESTS)
  add_subdirectory(test)
endif()
if(SYM_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(SYM_BUILD_PYTHON)
  add_subdirectory(python)
endif()
