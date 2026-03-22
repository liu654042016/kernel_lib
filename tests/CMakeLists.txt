add_executable(test_flash_attention test_flash_attention.cpp)
target_link_libraries(test_flash_attention PRIVATE kernel_lib torch::torch CUDA::cudart)
target_include_directories(test_flash_attention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)

add_executable(test_normalization test_normalization.cpp)
target_link_libraries(test_normalization PRIVATE kernel_lib torch::torch CUDA::cudart)
target_include_directories(test_normalization PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)

add_executable(test_activations test_activations.cpp)
target_link_libraries(test_activations PRIVATE kernel_lib torch::torch CUDA::cudart)
target_include_directories(test_activations PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernels)

add_test(NAME FlashAttention COMMAND test_flash_attention)
add_test(NAME Normalization COMMAND test_normalization)
add_test(NAME Activations COMMAND test_activations)
