cmake_minimum_required(VERSION 3.16)

project(mgm LANGUAGES C CXX)

include(CheckIPOSupported)

# The project uses C99 in the image I/O implementation and C++11 features in
# the MGM implementation.  Release builds provide the same -O3-style
# optimization level used by the original Makefile.
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
find_package(TIFF REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Some mixed Windows/WSL environments expose an Anaconda TIFF DLL through
# CMAKE_PREFIX_PATH.  On Unix, prefer the native libtiff shared library so the
# linker does not accidentally select a Windows .dll.
if(UNIX AND NOT APPLE)
    find_library(MGM_TIFF_LIBRARY
        NAMES tiff
        PATHS
            $ENV{CONDA_PREFIX}/lib
            /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}
            /usr/lib
            /lib/${CMAKE_LIBRARY_ARCHITECTURE}
            /lib
        NO_DEFAULT_PATH
    )
    if(NOT MGM_TIFF_LIBRARY)
        set(MGM_TIFF_LIBRARY TIFF::TIFF)
    endif()
else()
    set(MGM_TIFF_LIBRARY TIFF::TIFF)
endif()

add_executable(mgm
    mgm.cc
    img.cc
    point.cc
    iio/iio.c
)

target_include_directories(mgm PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/iio
)

target_compile_definitions(mgm PRIVATE NDEBUG)
target_compile_definitions(mgm PRIVATE DVEC_ALLOCATION_HACK)

# Cross-translation-unit optimization is especially important here because
# Point's tiny operators live in point.cc and are called in the innermost
# matching loops. Keep this transparent to the command-line interface.
check_ipo_supported(RESULT MGM_IPO_SUPPORTED OUTPUT MGM_IPO_ERROR)
if(MGM_IPO_SUPPORTED)
    set_property(TARGET mgm PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()

target_link_libraries(mgm PRIVATE
    JPEG::JPEG
    PNG::PNG
    ${MGM_TIFF_LIBRARY}
    OpenMP::OpenMP_CXX
)

if(UNIX AND NOT APPLE)
    target_link_libraries(mgm PRIVATE m)
endif()

install(TARGETS mgm RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_mi
        tests/test_mi.cc
        img.cc
    )
    target_include_directories(test_mi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME mutual_information_properties COMMAND test_mi)

    add_executable(test_fast_cost
        tests/test_fast_cost.cc
        img.cc
        point.cc
        iio/iio.c
    )
    target_include_directories(test_fast_cost PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/iio
    )
    target_compile_definitions(test_fast_cost PRIVATE NDEBUG DVEC_ALLOCATION_HACK)
    target_link_libraries(test_fast_cost PRIVATE
        JPEG::JPEG
        PNG::PNG
        ${MGM_TIFF_LIBRARY}
        OpenMP::OpenMP_CXX
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_fast_cost PRIVATE m)
    endif()
    add_test(NAME optimized_cost_equivalence COMMAND test_fast_cost)
    set_tests_properties(optimized_cost_equivalence PROPERTIES
        ENVIRONMENT "CENSUS_NCC_WIN=9;NCC_EXACT=0"
    )
endif()
