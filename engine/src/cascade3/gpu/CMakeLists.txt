# engine/src/cascade3/gpu/CMakeLists.txt - the Cascade-3 GPU execution engine's build.
#
# The CPU unit test (the LRU expert cache's bookkeeping, c3_gpu_lru_test.cpp) needs no
# GPU, no toolkit and no downloads:
#
#   cmake -S engine/src/cascade3/gpu -B build-cascade3-gpu && cmake --build build-cascade3-gpu -j && ctest --test-dir build-cascade3-gpu --output-on-failure
#
# The engine library (libc3_gpu_engine.a, from c3_gpu_engine.cu) builds only when the CUDA
# language is available: standalone, that means a CUDAToolkit on the machine (compiling
# needs the toolkit, not a card; running it needs the card).  The library is
# self-contained - c3_gpu_engine.cu pulls the sibling kernel definitions in through their
# own headers (the same single-TU shape the sibling .cu files use) - so it links nothing
# but cudart and cublas, and on a node without a toolkit the whole CUDA side is a no-op:
# the test still builds, and folding this directory into cascade3/ never breaks a
# CPU-only configure.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_gpu LANGUAGES CXX)
    set(C3_GPU_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_gpu_lru_test c3_gpu_lru_test.cpp)
target_include_directories(c3_gpu_lru_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_gpu_lru_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_gpu_lru_test COMMAND c3_gpu_lru_test)

# --- optional CUDA side ---
get_property(_c3_gpu_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_GPU_STANDALONE AND NOT "CUDA" IN_LIST _c3_gpu_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere), the sibling subdirs' standalone default;
        # a caller's CMAKE_CUDA_ARCHITECTURES stands.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_gpu_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_gpu_engine "off")
if("CUDA" IN_LIST _c3_gpu_languages)
    add_library(c3_gpu_engine STATIC c3_gpu_engine.cu)
    target_include_directories(c3_gpu_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(c3_gpu_engine PUBLIC CUDA::cudart CUDA::cublas)
    set(_c3_gpu_engine "on")
endif()

if(C3_GPU_STANDALONE)
    message(STATUS "c3_gpu: CPU test registered (c3_gpu_lru_test); engine library: ${_c3_gpu_engine}")
endif()
