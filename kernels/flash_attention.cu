#include "flash_attention.h"
#include <ATen/cuda/CUDAContext.h>

namespace kernel_lib {

template __global__ void flash_attention_kernel<__half, 64, true, false>(
    const __half*, const __half*, const __half*, __half*, float*, float, int, float, unsigned long long);
template __global__ void flash_attention_kernel<__half, 128, true, false>(
    const __half*, const __half*, const __half*, __half*, float*, float, int, float, unsigned long long);
template __global__ void flash_attention_kernel<__half, 64, false, false>(
    const __half*, const __half*, const __half*, __half*, float*, float, int, float, unsigned long long);
template __global__ void flash_attention_kernel<__half, 128, false, false>(
    const __half*, const __half*, const __half*, __half*, float*, float, int, float, unsigned long long);

} // namespace kernel_lib
