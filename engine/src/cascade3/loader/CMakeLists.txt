# engine/src/cascade3/loader/CMakeLists.txt - standalone build for the Cascade-3 safetensors
# shard reader's CPU test.
#
# The reader is one header (c3_safetensors.hpp); this directory adds only its test, which
# writes its own tiny synthetic shards into a temp dir (no real weights, no downloads, no GPU,
# no toolkit):
#
#   cmake -S engine/src/cascade3/loader -B build-cascade3-loader
#   cmake --build build-cascade3-loader -j
#   ctest --test-dir build-cascade3-loader --output-on-failure
#
# Folding this directory into cascade3/CMakeLists.txt is one line: add_subdirectory(loader)
# (the same one-liner mamba2/, weights/ and runtime/ wait for).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_loader LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_safetensors_test c3_safetensors_test.cpp)
target_include_directories(c3_safetensors_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_safetensors_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_safetensors_test COMMAND c3_safetensors_test)
