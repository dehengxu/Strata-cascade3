# engine/src/cascade3/serve/CMakeLists.txt - the Cascade-3 --serve line protocol: the header-only parser and
# session (c3_serve_proto.hpp) and its CPU unit test.  No GPU, no toolkit, no network, nothing of the other
# cascade3 subdirs:
#
#   cmake -S engine/src/cascade3/serve -B build-cascade3-serve && cmake --build build-cascade3-serve -j && ctest --test-dir build-cascade3-serve --output-on-failure
#
# The strata-cascade3 CUDA binary arrives with its own tickets: it includes this header and hands the session its
# engine's step callback, so the test and the engine speak byte-identical protocol lines.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3_serve LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(c3_serve_proto_test c3_serve_proto_test.cpp)
target_include_directories(c3_serve_proto_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_serve_proto_test COMMAND c3_serve_proto_test)
endif()
