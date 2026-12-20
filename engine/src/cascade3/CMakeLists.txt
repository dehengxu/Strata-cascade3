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
# The CUDA engine (strata-cascade3) arrives with its own tickets; this tree stays CPU-buildable the whole way.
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

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_config_test COMMAND c3_config_test)
  add_test(NAME c3_e2e_test COMMAND c3_e2e_test)
endif()
