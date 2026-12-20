# engine/src/cascade3/CMakeLists.txt - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe), the sibling-engine skeleton.
# CPU-only today: the config layer (the 52-letter pattern parser, the dimensions and GGUF keys, the per-slot
# Mamba-2 and KV sizing) and its unit test.  No GPU, no toolkit, no network:
#
#   cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure
#
# The CUDA engine (strata-cascade3) arrives with its own tickets; this tree stays CPU-buildable the whole way.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3 LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(c3_config_test c3_config_test.cpp)
target_include_directories(c3_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_config_test COMMAND c3_config_test)
endif()
