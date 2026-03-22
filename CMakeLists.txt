cmake_minimum_required(VERSION 3.18)
project(kernel_lib LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Options
option(BUILD_TESTS "Build tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)

# Find packages
find_package(Torch REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# CUDA architectures to support
set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90 90a 100 110 120)

# Compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -use_fast_math")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-fPIC,-Wall")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g -lineinfo")
endif()

# Project sources
set(KERNEL_SOURCES
    kernels/flash_attention.cu
    kernels/flash_attention_varlen.cu
    kernels/linear_fused.cu
    kernels/normalization.cu
    kernels/positional_encoding.cu
    kernels/activation.cu
    kernels/kv_cache.cu
    kernels/common.cu
)

set(COMMON_HEADERS
    kernels/flash_attention.h
    kernels/linear_fused.h
    kernels/normalization.h
    kernels/positional_encoding.h
    kernels/activation.h
    kernels/kv_cache.h
    kernels/common.h
)

# Main library
add_library(kernel_lib STATIC ${KERNEL_SOURCES} ${COMMON_HEADERS})
target_include_directories(kernel_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kernel_lib PRIVATE CUDA::cudart CUDA::nvToolsExt)

# Python bindings
if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(torch_bindings)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Benchmarks
if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# Installation
include(GNUInstallDirs)
install(DIRECTORY kernels/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/kernel_lib
        FILES_PATTERN "*.h")
install(TARGETS kernel_lib
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
