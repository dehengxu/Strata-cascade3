# engine/src/cascade3/moe/CMakeLists.txt - standalone build for the Cascade-3 MoE
# reference pieces.
#
# The CPU unit test needs no GPU, no toolkit and no downloads:
#   cmake -S engine/src/cascade3/moe -B .scratch/c3-moe-build
#   cmake --build .scratch/c3-moe-build
#   ctest --test-dir .scratch/c3-moe-build --output-on-failure
#
# The CUDA skeletons (c3_moe_cuda.cu, from c3_moe_cuda.cuh) build only when the CUDA
# language is available: standalone, that means a CUDAToolkit on the machine; folded into
# the engine build (add_subdirectory from cascade3/), they build only when the engine build
# itself enabled CUDA. The CPU test never needs them, and on a CPU-only node the skeletons
# only have to compile where a toolkit exists - their runtime validation arrives with the
# engine tickets.
#
# Like mamba2/ and weights/, this directory is standalone on purpose (no edits to the files
# next to it, so the sibling tickets never conflict): folding it in later is one line,
#   add_subdirectory(moe)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_moe LANGUAGES CXX)
    set(C3_MOE_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_moe_ref_test c3_moe_ref_test.cpp)
target_include_directories(c3_moe_ref_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_moe_ref_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/W4>)
enable_testing()
add_test(NAME c3_moe_ref_test COMMAND c3_moe_ref_test)

# --- optional CUDA side ---
get_property(_c3_moe_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_MOE_STANDALONE AND NOT "CUDA" IN_LIST _c3_moe_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere); keep the standalone default on it.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_moe_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_moe_cuda "off")
if("CUDA" IN_LIST _c3_moe_languages)
    add_library(c3_moe_cuda STATIC c3_moe_cuda.cu)
    target_include_directories(c3_moe_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    set(_c3_moe_cuda "on")
endif()

if(C3_MOE_STANDALONE)
    message(STATUS "c3_moe: CPU unit test registered (c3_moe_ref_test); CUDA skeletons: ${_c3_moe_cuda}")
endif()
