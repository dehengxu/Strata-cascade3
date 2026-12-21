# engine/src/cascade3/mamba2/CMakeLists.txt - standalone build for the Cascade-3 Mamba-2
# reference pieces.
#
# The CPU parity test needs no GPU, no toolkit and no downloads:
#   cmake -S engine/src/cascade3/mamba2 -B .scratch/c3-mamba2-build
#   cmake --build .scratch/c3-mamba2-build
#   ctest --test-dir .scratch/c3-mamba2-build --output-on-failure
#
# The CUDA kernels (c3_mamba2_cuda.cu, from c3_mamba2_cuda.cuh) build only when the CUDA
# language is available: standalone, that means a CUDAToolkit on the machine; folded into the
# engine build (add_subdirectory from cascade3/), they build only when the engine build itself
# enabled CUDA. The CPU test never needs them.
#
# When PR-001039's cascade3/CMakeLists.txt lands, folding this directory in is one line:
#   add_subdirectory(mamba2)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_mamba2 LANGUAGES CXX)
    set(C3_MAMBA2_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_mamba2_ref_test c3_mamba2_ref_test.cpp)
target_include_directories(c3_mamba2_ref_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_mamba2_ref_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_mamba2_ref_test COMMAND c3_mamba2_ref_test)

# --- optional CUDA side ---
get_property(_c3_mamba2_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_MAMBA2_STANDALONE AND NOT "CUDA" IN_LIST _c3_mamba2_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere); keep the standalone default on it.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_mamba2_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_mamba2_cuda "off")
if("CUDA" IN_LIST _c3_mamba2_languages)
    add_library(c3_mamba2_cuda STATIC c3_mamba2_cuda.cu)
    target_include_directories(c3_mamba2_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    set(_c3_mamba2_cuda "on")
endif()

if(C3_MAMBA2_STANDALONE)
    message(STATUS "c3_mamba2: CPU parity test registered (c3_mamba2_ref_test); CUDA kernels: ${_c3_mamba2_cuda}")
endif()
