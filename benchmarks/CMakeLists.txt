add_executable(benchmark_flash_attention benchmark_flash_attention.cpp)
target_link_libraries(benchmark_flash_attention PRIVATE kernel_lib torch::torch CUDA::cudart)
target_include_directories(benchmark_flash_attention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)

add_executable(benchmark_mlp benchmark_mlp.cpp)
target_link_libraries(benchmark_mlp PRIVATE kernel_lib torch::torch CUDA::cudart)
target_include_directories(benchmark_mlp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)
