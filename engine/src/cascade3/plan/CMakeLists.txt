# engine/src/cascade3/plan/CMakeLists.txt - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe): the 16 GB VRAM /
# pinned-RAM memory planner.  CPU-only: the planner is a header and its unit test.  No GPU, no toolkit, no
# network:
#
#   cmake -S engine/src/cascade3/plan -B build-cascade3-plan && cmake --build build-cascade3-plan -j &&
#   ctest --test-dir build-cascade3-plan --output-on-failure
#
# The tree is self-contained (the planner header includes nothing of the sibling tickets; the test reads
# ../weights/c3_weights_spec.hpp only to cross-check the bucket sums) and builds before, after or without them.
# The CUDA engine (strata-cascade3) arrives with its own tickets; this tree stays CPU-buildable the whole way.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3_plan LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(c3_memory_plan_test c3_memory_plan_test.cpp)
target_include_directories(c3_memory_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_memory_plan_test COMMAND c3_memory_plan_test)
endif()
