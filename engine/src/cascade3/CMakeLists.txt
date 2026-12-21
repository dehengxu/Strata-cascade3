# engine/src/cascade3/CMakeLists.txt - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe), the sibling-engine
# skeleton: the whole CPU bring-up tree in one build.  The six merged subdirs (mamba2, attn, moe, weights, plan,
# runtime) fold in here beside the config layer (the 52-letter pattern parser, the dimensions and GGUF keys, the
# per-slot Mamba-2 and KV sizing) and the end-to-end test that drives config -> memory plan -> the 52-block
# trunk -> greedy generation.  No GPU, no toolkit, no network:
#
#   cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure
#
# Every subdir keeps its own CMakeLists.txt and stays standalone-buildable on its own; folding it in here is one
# add_subdirectory line and nothing else.  The CUDA kernels inside mamba2/, attn/ and moe/ build only when CUDA
# is already an enabled language (standalone: a CUDAToolkit on the machine; inside the engine build: when the
# engine itself enabled CUDA) - the CPU tests never need them.
#
# The engine binary (strata-cascade3, c3_main.cpp) builds whenever this tree configures, CPU-only by default.
# -DSTRATA_CASCADE3_CUDA=ON opts the binary into the CUDA kernels: this file then enables the CUDA language
# (a CUDAToolkit is required, and configure fails without one) before the subdirs fold in, so the three
# c3_<name>_cuda static libraries build beside their CPU tests and the binary links them.  Inside the engine
# build the engine's own CUDA decision stands: a build that already enabled CUDA builds the kernels without
# the flag, and STRATA_CASCADE3_CUDA=ON reuses the enabled language instead of re-deciding anything.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3 LANGUAGES CXX)
  # Standalone, the CPU tests always build: weights/ and plan/ register theirs only under STRATA_BUILD_TESTS
  # (the engine build's switch), so the standalone configure defaults it ON.  Inside the engine build the
  # engine's own value stands.
  if(NOT DEFINED STRATA_BUILD_TESTS)
    set(STRATA_BUILD_TESTS ON)
  endif()
endif()

# The engine binary's two switches (cache entries, so -D wins over these defaults and the engine build's
# own values stand, the way STRATA_BUILD_TESTS's do).
option(STRATA_CASCADE3_MAIN "build the strata-cascade3 engine binary (c3_main.cpp)" ON)
option(STRATA_CASCADE3_CUDA "link the GPU side into strata-cascade3: the gpu/ engine library (c3_gpu_engine) and, in its absence, the mamba2/attn/moe CUDA kernels; needs a CUDAToolkit (configure fails without one)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The engine binary's CUDA side, decided before the subdirs fold in (they build their c3_<name>_cuda
# libraries only when CUDA is already an enabled language).  The engine's floor is sm_80 (Ampere), the
# subdirs' standalone default; a caller's CMAKE_CUDA_ARCHITECTURES stands.
if(STRATA_CASCADE3_MAIN AND STRATA_CASCADE3_CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
endif()

add_executable(c3_config_test c3_config_test.cpp)
target_include_directories(c3_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The shared host sampler's CPU test (gpu/c3_gpu_sampling.hpp): no GPU, no toolkit.  It is
# registered here, not in gpu/ (which only folds in under STRATA_CASCADE3_CUDA), so the
# plain CPU-only build runs it beside the other ctest targets - and the CUDA build runs it
# through the same registration.
add_executable(c3_gpu_sampling_test gpu/c3_gpu_sampling_test.cpp)
target_include_directories(c3_gpu_sampling_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_gpu_sampling_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)

# The six merged subdirs, in merge order.  No target name collides: each subdir's test target is unique
# (c3_mamba2_ref_test, c3_attn_ref_test, c3_moe_ref_test, c3_weights_spec_test, c3_memory_plan_test,
# c3_forward_test), and the optional CUDA side of mamba2/, attn/ and moe/ adds c3_<name>_cuda only when CUDA is
# an enabled language.
add_subdirectory(mamba2)
add_subdirectory(attn)
add_subdirectory(moe)
add_subdirectory(weights)
add_subdirectory(plan)
add_subdirectory(runtime)

# The GPU execution engine's directory (gpu/), under the same flag that opts the binary into the CUDA kernels:
# c3_gpu_engine.{hpp,cu} is the whole-trunk decode-step engine (its CPU unit test c3_gpu_lru_test folds in beside
# the other subdirs' tests - no target name collides).  With the engine library on the tree the binary links it
# INSTEAD of the c3_<name>_cuda kernel libraries below (the three sibling kernels and the quant/ Q4G32 GEMV),
# never both: c3_gpu_engine.cu compiles the sibling kernel headers and the Q4G32 GEMV header itself (the same
# single-TU shape their own .cu files use), so the kernel definitions would collide.  The engine build that
# enabled CUDA without this flag keeps the three-library link.
if(STRATA_CASCADE3_CUDA)
  add_subdirectory(gpu)
endif()

# The end-to-end test: the real config, the real 16 GB plan (the [c3] PLAN line), the full 52-block trunk,
# greedy generation over four steps, slot-indexed state isolation.  CPU only, like everything in this tree.
add_executable(c3_e2e_test c3_e2e_test.cpp)
target_include_directories(c3_e2e_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The prompt-prefix checkpoint test: the hit/miss decision logic, the Mamba-2 snapshot/restore
# equivalence (continuing from a saved layer snapshot == a full fresh run, bitwise), and the
# attention position-boundary equivalence (the stale KV a previous generation left behind is
# never read).  CPU only, like everything in this tree.
add_executable(c3_prefix_cache_test c3_prefix_cache_test.cpp)
target_include_directories(c3_prefix_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The real-weights parity check: a real checkpoint's BF16 shards + Step 1 reference .npy files in, a
# per-layer hidden-state and logits comparison out.  A tool, not a test: it needs files on disk (no
# model and no references exist in CI), so it registers no ctest entry and the eight tests above stay
# untouched.  Built whenever this tree is configured; see the header of c3_parity_check.cpp for the
# CLI, the file conventions and the memory model.
add_executable(c3_parity_check c3_parity_check.cpp)
target_include_directories(c3_parity_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_parity_check PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)

# The engine binary: --plan-only and --serve over the merged tree (see the header of c3_main.cpp for
# the CLI, the backends and the protocol).  An optional target like the engine build's other switches:
# STRATA_CASCADE3_MAIN=ON here is the standalone default, and inside the engine build the engine's own
# value stands.  Registers no ctest entry, so the tests above stay untouched.  With the CUDA
# language enabled (STRATA_CASCADE3_CUDA=ON above, or the engine build's own choice) the binary links
# the GPU side: the c3_gpu_engine engine library when the gpu/ subdir folded in above (the bridge TU
# c3_gpu_bridge.cu compiles into the binary - it is the C++-linkable facade over the nvcc-only engine
# class), and the three kernel libraries otherwise (a build that enabled CUDA without the flag, the
# probe-only backend).  CUDA::cudart_static keeps the binary runnable on machines with no CUDA runtime
# installed, which the cpu fallback depends on; CUDA::cublas is the engine's BF16 GEMV path.
if(STRATA_CASCADE3_MAIN)
  # --- Windows/MSVC CUDA compile fix ---
  # Two problems on Windows + MSBuild, both in how CMake hands a .cu to nvcc:
  #
  # 1) target_sources() of a .cu into a CXX executable makes CMake compile it with
  #    `nvcc -x cu ... -o file.obj source.cu`, which nvcc rejects with
  #    "A single input file is required for a non-link phase when an outputfile is specified".
  #    Declaring the source's LANGUAGE as CUDA makes CMake use the CUDA source-file rule
  #    instead.  The declaration must precede the target_sources() call below.
  #
  # 2) /W4 is an MSVC warning level, not an nvcc option.  CMake passes it straight to
  #    nvcc, which then treats it as an input file and fails with the same misleading
  #    "single input file" error.  It has to reach the host compiler as -Xcompiler=/W4
  #    instead - hence the $<COMPILE_LANGUAGE:CXX> guard on every /W4 below, which keeps
  #    the flag off the CUDA compile lines.
  if(MSVC)
    set_source_files_properties(c3_gpu_bridge.cu PROPERTIES LANGUAGE CUDA)
  endif()

  add_executable(strata-cascade3 c3_main.cpp)
  target_include_directories(strata-cascade3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(strata-cascade3 PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
      $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
  get_property(_c3_main_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  if("CUDA" IN_LIST _c3_main_languages)
    if(TARGET c3_gpu_engine)
      target_sources(strata-cascade3 PRIVATE c3_gpu_bridge.cu)
      target_link_libraries(strata-cascade3 PRIVATE
          c3_gpu_engine CUDA::cudart_static CUDA::cublas)
      target_compile_definitions(strata-cascade3 PRIVATE
          C3_MAIN_WITH_CUDA=1 STRATA_CASCADE3_HAS_GPU_ENGINE=1)
    else()
      target_link_libraries(strata-cascade3 PRIVATE
          c3_mamba2_cuda c3_attn_cuda c3_moe_cuda CUDA::cudart_static)
      target_compile_definitions(strata-cascade3 PRIVATE C3_MAIN_WITH_CUDA=1)
    endif()
  endif()
  unset(_c3_main_languages)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_config_test COMMAND c3_config_test)
  add_test(NAME c3_gpu_sampling_test COMMAND c3_gpu_sampling_test)
  add_test(NAME c3_e2e_test COMMAND c3_e2e_test)
  add_test(NAME c3_prefix_cache_test COMMAND c3_prefix_cache_test)
endif()
