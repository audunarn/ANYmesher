cmake_minimum_required(VERSION 3.15)
project(ANYmesherCore LANGUAGES CXX)

add_library(anymesher_core INTERFACE)
add_library(ANYmesher::core ALIAS anymesher_core)
target_include_directories(anymesher_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(anymesher_core INTERFACE cxx_std_17)

# Keep the exact transform contract in sync with setup.py, including LTO.
if(MSVC)
    target_compile_options(anymesher_core INTERFACE /fp:precise)
else()
    set(ieee_options -fno-fast-math -fno-unsafe-math-optimizations
        -fno-associative-math -fno-reciprocal-math -fno-finite-math-only
        -ffp-contract=off)
    target_compile_options(anymesher_core INTERFACE ${ieee_options})
    target_link_options(anymesher_core INTERFACE ${ieee_options})
endif()

option(ANYMESHER_CORE_TESTS "Build standalone core contract tests" OFF)
if(ANYMESHER_CORE_TESTS)
    enable_testing()
    add_executable(anymesher_core_tests tests/core.cpp)
    target_link_libraries(anymesher_core_tests PRIVATE ANYmesher::core)
    add_test(NAME core_contracts COMMAND anymesher_core_tests)
endif()
