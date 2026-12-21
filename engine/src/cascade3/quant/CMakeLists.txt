# engine/src/cascade3/quant/CMakeLists.txt - standalone build for the Cascade-3 Q4G32
# quantization module: the CPU unit test, the BF16 -> Q4G32 pack builder, and (where a CUDA
# toolkit exists) the Q4G32 GEMV.
#
# The CPU targets need no GPU, no toolkit and no downloads:
#   cmake -S engine/src/cascade3/quant -B .scratch/c3-quant-build
#   cmake --build .scratch/c3-quant-build -j
#   ctest --test-dir .scratch/c3-quant-build --output-on-failure
#
# The CUDA side (c3_q4g32_cuda.cu, from c3_q4g32_cuda.cuh) builds only when the CUDA language
# is available: standalone, that means a CUDAToolkit on the machine; folded into the engine
# build (add_subdirectory from cascade3/), it builds only when the engine build itself enabled
# CUDA. The CPU test never needs it, and on a CPU-only node the GEMV only has to compile where
# a toolkit exists - its runtime validation arrives with the engine tickets.
#
# Like mamba2/, attn/, moe/, loader/, weights/ and runtime/, this directory is standalone on
# purpose (no edits to the files next to it, so the sibling tickets never conflict): folding
# it in later is one line,
#   add_subdirectory(quant)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_quant LANGUAGES CXX)
    set(C3_QUANT_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_q4g32_test c3_q4g32_test.cpp)
target_include_directories(c3_q4g32_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_q4g32_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_q4g32_test COMMAND c3_q4g32_test)

add_executable(c3_q4g32_expert_test c3_q4g32_expert_test.cpp)
target_include_directories(c3_q4g32_expert_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_q4g32_expert_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
add_test(NAME c3_q4g32_expert_test COMMAND c3_q4g32_expert_test)

add_executable(c3_quantize c3_quantize.cpp)
target_include_directories(c3_quantize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_quantize PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)

# --- optional CUDA side ---
get_property(_c3_quant_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_QUANT_STANDALONE AND NOT "CUDA" IN_LIST _c3_quant_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere); keep the standalone default on it. A 5060 Ti
        # (sm_120) build overrides CMAKE_CUDA_ARCHITECTURES on the command line.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        # C++20, not the engine's CUDA-side 17: the format header this GEMV includes uses
        # C++20 in its host-side helpers.
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_quant_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_quant_cuda "off")
if("CUDA" IN_LIST _c3_quant_languages)
    add_library(c3_q4g32_cuda STATIC c3_q4g32_cuda.cu)
    target_include_directories(c3_q4g32_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    set(_c3_quant_cuda "on")
endif()

if(C3_QUANT_STANDALONE)
    message(STATUS "c3_quant: CPU unit tests registered (c3_q4g32_test, c3_q4g32_expert_test), "
                   "pack builder (c3_quantize); CUDA GEMV: ${_c3_quant_cuda}")
endif()
