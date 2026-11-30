cmake_minimum_required(VERSION 3.20)

project(rpctri_turbo VERSION 1.0.0 LANGUAGES CXX)

option(RPCTRI_TURBO_TESTS "Build the numerical tests" ON)
option(RPCTRI_TURBO_BENCH "Build the native benchmark executable" ON)
option(RPCTRI_TURBO_PYTHON "Build the pybind11 extension" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Baseline flags. /fp:precise keeps the floating-point contract identical to the
# reference implementation; link-time code generation is deliberately off so the
# AVX translation unit can never be inlined into a baseline caller.
if(MSVC)
    # /O2 already implies /Ob2; measuring /Ob3 on this code showed no gain.
    # /wd4324: over-aligned members are padded on purpose (cache-line isolation
    # for the pool counters, 32-byte vector loads for the camera tables).
    set(RPCTRI_TURBO_FLAGS /O2 /fp:precise /W4 /permissive- /wd4324)
    # AVX is enough: the kernel needs no AVX2 or FMA instruction, and measuring
    # /arch:AVX2 on this code showed no gain, so the wider CPU coverage wins.
    set(RPCTRI_TURBO_AVX_FLAG /arch:AVX)
else()
    set(RPCTRI_TURBO_FLAGS -O3 -ffp-contract=off -Wall -Wextra)
    set(RPCTRI_TURBO_AVX_FLAG -mavx)
endif()

add_library(rpctri_turbo STATIC
    src/api.cpp
    src/thread_pool.cpp
    src/kernel_baseline.cpp
    src/kernel_avx.cpp
)
target_include_directories(rpctri_turbo
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(rpctri_turbo PRIVATE ${RPCTRI_TURBO_FLAGS})
target_compile_features(rpctri_turbo PUBLIC cxx_std_17)
set_source_files_properties(src/kernel_avx.cpp PROPERTIES
    COMPILE_OPTIONS "${RPCTRI_TURBO_AVX_FLAG}")

find_package(Threads REQUIRED)
target_link_libraries(rpctri_turbo PUBLIC Threads::Threads)

if(RPCTRI_TURBO_TESTS)
    enable_testing()
    add_executable(rpctri_turbo_tests tests/test_core.cpp)
    target_link_libraries(rpctri_turbo_tests PRIVATE rpctri_turbo)
    target_compile_options(rpctri_turbo_tests PRIVATE ${RPCTRI_TURBO_FLAGS})
    add_test(NAME rpctri_turbo_tests COMMAND rpctri_turbo_tests)
endif()

if(RPCTRI_TURBO_BENCH)
    add_executable(rpctri_turbo_bench bench/bench.cpp)
    target_link_libraries(rpctri_turbo_bench PRIVATE rpctri_turbo)
    target_compile_options(rpctri_turbo_bench PRIVATE ${RPCTRI_TURBO_FLAGS})
endif()

if(RPCTRI_TURBO_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE PYBIND11_CMAKE_DIR_RESULT
        )
        if(NOT PYBIND11_CMAKE_DIR_RESULT EQUAL 0)
            message(FATAL_ERROR "pybind11 is required: python -m pip install pybind11")
        endif()
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        find_package(pybind11 CONFIG REQUIRED)
    endif()
    pybind11_add_module(_native python/module.cpp)
    target_link_libraries(_native PRIVATE rpctri_turbo)
    target_compile_options(_native PRIVATE ${RPCTRI_TURBO_FLAGS})

    # Drop the extension next to the pure-Python wrapper so the checkout is
    # directly importable without an install step.
    set(RPCTRI_TURBO_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/rpctri_turbo")
    foreach(config "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
        set_target_properties(_native PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY${config} "${RPCTRI_TURBO_PACKAGE_DIR}"
            RUNTIME_OUTPUT_DIRECTORY${config} "${RPCTRI_TURBO_PACKAGE_DIR}"
        )
    endforeach()
    add_custom_command(TARGET _native POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:_native>"
            "${RPCTRI_TURBO_PACKAGE_DIR}/$<TARGET_FILE_NAME:_native>"
    )
endif()

include(GNUInstallDirs)
install(TARGETS rpctri_turbo ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
