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
option(STRATA_CASCADE3_CUDA "link the mamba2/attn/moe CUDA kernels into strata-cascade3; needs a CUDAToolkit (configure fails without one)" OFF)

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

# The end-to-end test: the real config, the real 16 GB plan (the [c3] PLAN line), the full 52-block trunk,
# greedy generation over four steps, slot-indexed state isolation.  CPU only, like everything in this tree.
add_executable(c3_e2e_test c3_e2e_test.cpp)
target_include_directories(c3_e2e_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The real-weights parity check: a real checkpoint's BF16 shards + Step 1 reference .npy files in, a
# per-layer hidden-state and logits comparison out.  A tool, not a test: it needs files on disk (no
# model and no references exist in CI), so it registers no ctest entry and the eight tests above stay
# untouched.  Built whenever this tree is configured; see the header of c3_parity_check.cpp for the
# CLI, the file conventions and the memory model.
add_executable(c3_parity_check c3_parity_check.cpp)
target_include_directories(c3_parity_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_parity_check PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The engine binary: --plan-only and --serve over the merged tree (see the header of c3_main.cpp for
# the CLI, the backends and the protocol).  An optional target like the engine build's other switches:
# STRATA_CASCADE3_MAIN=ON here is the standalone default, and inside the engine build the engine's own
# value stands.  Registers no ctest entry, so the eight tests above stay untouched.  With the CUDA
# language enabled (STRATA_CASCADE3_CUDA=ON above, or the engine build's own choice) the binary links
# the three kernel libraries the subdirs built; CUDA::cudart_static keeps the binary runnable on
# machines with no CUDA runtime installed, which the cpu fallback depends on.
if(STRATA_CASCADE3_MAIN)
  add_executable(strata-cascade3 c3_main.cpp)
  target_include_directories(strata-cascade3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(strata-cascade3 PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
      $<$<CXX_COMPILER_ID:MSVC>:/W4>)
  get_property(_c3_main_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  if("CUDA" IN_LIST _c3_main_languages)
    target_link_libraries(strata-cascade3 PRIVATE
        c3_mamba2_cuda c3_attn_cuda c3_moe_cuda CUDA::cudart_static)
    target_compile_definitions(strata-cascade3 PRIVATE C3_MAIN_WITH_CUDA=1)
  endif()
  unset(_c3_main_languages)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_config_test COMMAND c3_config_test)
  add_test(NAME c3_e2e_test COMMAND c3_e2e_test)
endif()
