cmake_minimum_required(VERSION 3.18)

pybind11_add_module(_C 
    bindings.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/flash_attention.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/flash_attention_varlen.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/linear_fused.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/normalization.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/positional_encoding.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/activation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/kv_cache.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels/common.cu
)

target_include_directories(_C PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/../kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(_C PRIVATE 
    kernel_lib
    torch::torch
    CUDA::cudart
)

set_target_properties(_C PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../kernel_lib
)
