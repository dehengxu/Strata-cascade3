# engine/src/cascade3/weights/CMakeLists.txt - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe): the weight tensor
# table and the safetensors / GGUF validator.  CPU-only: the tensor table and its unit test.  No GPU, no toolkit,
# no network:
#
#   cmake -S engine/src/cascade3/weights -B build-cascade3-weights && cmake --build build-cascade3-weights -j &&
#   ctest --test-dir build-cascade3-weights --output-on-failure
#
# The tree is self-contained (it includes nothing of the sibling config ticket beside it) and builds before, after
# or without that PR.  The CUDA engine (strata-cascade3) arrives with its own tickets; this tree stays
# CPU-buildable the whole way.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3_weights LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(c3_weights_spec_test c3_weights_spec_test.cpp)
target_include_directories(c3_weights_spec_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_weights_spec_test COMMAND c3_weights_spec_test)
endif()
