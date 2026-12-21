# engine/src/cascade3/runtime/CMakeLists.txt - standalone build for the Cascade-3 trunk
# driver's CPU test.
#
# The driver is one header (c3_forward.hpp); this directory adds only its test.  No GPU, no
# toolkit, no downloads:
#
#   cmake -S engine/src/cascade3/runtime -B build-cascade3-runtime
#   cmake --build build-cascade3-runtime -j
#   ctest --test-dir build-cascade3-runtime --output-on-failure
#
# Folding this directory into cascade3/CMakeLists.txt is one line: add_subdirectory(runtime)
# (the same one-liner mamba2/ and weights/ wait for).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_runtime LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_forward_test c3_forward_test.cpp)
target_include_directories(c3_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_forward_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_forward_test COMMAND c3_forward_test)
