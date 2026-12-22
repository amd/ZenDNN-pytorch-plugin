#******************************************************************************
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
# All rights reserved.
#******************************************************************************

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(zentorch)
include(FetchContent)

# C++ standard: PyTorch >= 2.14 headers require C++20. setup.py always passes
# -DCMAKE_CXX_STANDARD=20. ZenDNN is added via FetchContent (child scope) and
# pins its own standard, so this stays scoped to zentorch's targets.
if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
message(STATUS "zentorch: building with C++${CMAKE_CXX_STANDARD}")

# set cmake folder as a place to search for .cmake files
set(CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake/modules)

get_filename_component(PLUGIN_PARENT_DIR ${CMAKE_CURRENT_SOURCE_DIR} DIRECTORY)

set(ZENDNN_PARENT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

file(MAKE_DIRECTORY ${ZENDNN_PARENT_DIR})

set(ZENDNNL_FWK_INJECTED_AMDBLIS OFF CACHE BOOL "framework injected amdblis")
set(ZENDNNL_AMDBLIS_FWK_INJECTED OFF CACHE BOOL "framework amdblis-injected")
include(zendnnl)
include(ZenDnnlFwkIntegrate)

find_package(Torch REQUIRED)

# build mha kernel
find_package(CPUkernels REQUIRED)

set(COMPILER_NAME "${CMAKE_CXX_COMPILER_ID}")
set(COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")

configure_file ("${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/cpp/Config.hpp.in"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/cpp/Config.hpp")

add_dependencies(CPUkernels zendnnl::zendnnl_archive)
set_target_properties(CPUkernels PROPERTIES EXCLUDE_FROM_ALL ON)

# libzentorch.so is stable-ABI only. It links libtorch_cpu.so alone (unversioned
# soname, no RPATH), so it loads on any torch >= the torch it was built with.
# find_package(Torch) sets TORCH_INSTALL_PREFIX to the torch package root.
set(ZENTORCH_TORCH_CPU_LIB "${TORCH_INSTALL_PREFIX}/lib/libtorch_cpu.so")
if(NOT EXISTS "${ZENTORCH_TORCH_CPU_LIB}")
    message(FATAL_ERROR "libtorch_cpu.so not found at ${ZENTORCH_TORCH_CPU_LIB}")
endif()

# Globs, so a newly added op is part of the library by default. setup.py audits
# the result with scripts/check-torch-abi.py.
file(GLOB ZENTORCH_CPP_SOURCES "${CMAKE_SOURCE_DIR}/src/cpu/cpp/*.cpp")
set(ZENTORCH_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/src/cpu/cpp/")

# Kernels live under kernels/, outside the glob above. Compile them here so
# libCPUkernels.a stays out of this library. FindCPUkernels.cmake already puts
# the AVX-512 flags on these sources; setting them again would replace those
# flags and drop -fPIC. This is the same recursive glob FindCPUkernels.cmake
# uses, so a kernel added later under kernels/ cannot end up in that archive
# only, which nothing links, and leave undefined zentorch:: symbols here.
file(GLOB_RECURSE ZENTORCH_KERNEL_SOURCES
    "${CMAKE_SOURCE_DIR}/src/cpu/cpp/kernels/*.cpp")
list(APPEND ZENTORCH_CPP_SOURCES ${ZENTORCH_KERNEL_SOURCES})

# TODO(ZENAI-6032): compile every source above with -DTORCH_STABLE_ONLY, minus an
# explicit list of files not converted yet, so new files get the check by
# default. The audit only sees imported symbols, not inline code from headers.
# Blockers to remove first: torch/all.h, cpuinfo.h (cpuinfo_isa is a torch-internal
# struct whose layout can change in a later torch, which the audit cannot see),
# c10::kX and the c10 Half/BFloat16/ScalarType headers in Utils.hpp, ATen/ATen.h
# (Ops.hpp, DynamicQLinear.*), c10/util/StringUtil.h (c10::Join), c10::irange and
# c10::IntArrayRef. The GDN file ChunkGatedDeltaRuleFwd.cpp (ATen/cpu/vec) stays
# off the flag for now.
add_library(zentorch SHARED ${ZENTORCH_CPP_SOURCES})
add_dependencies(zentorch zendnnl::zendnnl_archive)
target_compile_features(zentorch PUBLIC cxx_std_17)
# Remap paths so ZENTORCH_CHECK and similar macros print paths relative to the
# source tree instead of absolute build-host paths.
target_compile_options(zentorch PRIVATE
    -fopenmp
    -ffile-prefix-map=${CMAKE_SOURCE_DIR}/=)
target_include_directories(zentorch PRIVATE
    ${ZENTORCH_INCLUDE_DIR}
    ${ZENDNNL_LIBRARY_INC_DIR})
# SYSTEM so -Wall -Werror does not apply inside torch's own headers.
target_include_directories(zentorch SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(zentorch PRIVATE
    zendnnl::zendnnl_archive
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
    rt)
target_link_options(zentorch PRIVATE
    "LINKER:--exclude-libs,ALL"
    "LINKER:--no-as-needed"
    "${ZENTORCH_TORCH_CPU_LIB}"
    "LINKER:--as-needed")
set_target_properties(zentorch PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib/
    BUILD_RPATH ""
    INSTALL_RPATH "")

if(DEFINED INSTALL_LIB_DIR)
    add_custom_command(
        TARGET zentorch POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_SOURCE_DIR}/${INSTALL_LIB_DIR}/${PROJECT_NAME}
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:zentorch>
            ${CMAKE_SOURCE_DIR}/${INSTALL_LIB_DIR}/${PROJECT_NAME}/)
endif()

# Set default build type
if(NOT CMAKE_BUILD_TYPE)
    message(STATUS "Build type not set - defaulting to Release")
    set(CMAKE_BUILD_TYPE "Release")
endif()
