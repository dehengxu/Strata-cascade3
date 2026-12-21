# engine/src/cascade3/attn/CMakeLists.txt - standalone build for the Cascade-3 attention
# reference pieces.
#
# The CPU parity test needs no GPU, no toolkit and no downloads:
#   cmake -S engine/src/cascade3/attn -B .scratch/c3-attn-build
#   cmake --build .scratch/c3-attn-build
#   ctest --test-dir .scratch/c3-attn-build --output-on-failure
#
# The CUDA decode kernel skeleton (c3_attn_cuda.cu, from c3_attn_cuda.cuh) is guarded behind
# CUDA language availability: standalone, that means a CUDA toolkit on the machine (compiling
# needs the toolkit, not a GPU; the skeleton is not run here); folded into the engine build
# (add_subdirectory from cascade3/), it builds only when the engine build itself enabled CUDA.
# The CPU test never needs it.
#
# When the cascade3/CMakeLists.txt folds the reference slices in, this directory is one line:
#   add_subdirectory(attn)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_attn LANGUAGES CXX)
    set(C3_ATTN_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
    endif()
endif()

add_executable(c3_attn_ref_test c3_attn_ref_test.cpp)
target_include_directories(c3_attn_ref_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_attn_ref_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_attn_ref_test COMMAND c3_attn_ref_test)

# --- optional CUDA side: the decode kernel skeleton ---
get_property(_c3_attn_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_ATTN_STANDALONE AND NOT "CUDA" IN_LIST _c3_attn_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere); keep the standalone default on it.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_attn_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_attn_cuda "off")
if("CUDA" IN_LIST _c3_attn_languages)
    add_library(c3_attn_cuda STATIC c3_attn_cuda.cu)
    target_include_directories(c3_attn_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    set(_c3_attn_cuda "on")
endif()

if(C3_ATTN_STANDALONE)
    message(STATUS "c3_attn: CPU parity test registered (c3_attn_ref_test); CUDA decode skeleton: ${_c3_attn_cuda}")
endif()
