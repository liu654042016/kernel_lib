#include "flash_attention.h"

namespace kernel_lib {

template __global__ void flash_attention_varlen_kernel<__half, 64, true>(
    const __half*, const __half*, const __half*, __half*, float*,
    const int32_t*, const int32_t*, float);
template __global__ void flash_attention_varlen_kernel<__half, 128, true>(
    const __half*, const __half*, const __half*, __half*, float*,
    const int32_t*, const int32_t*, float);
template __global__ void flash_attention_varlen_kernel<__half, 64, false>(
    const __half*, const __half*, const __half*, __half*, float*,
    const int32_t*, const int32_t*, float);
template __global__ void flash_attention_varlen_kernel<__half, 128, false>(
    const __half*, const __half*, const __half*, __half*, float*,
    const int32_t*, const int32_t*, float);

} // namespace kernel_lib
