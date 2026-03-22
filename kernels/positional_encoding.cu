#include "positional_encoding.h"

namespace kernel_lib {

template __global__ void rotary_embedding_kernel<__half, 64>(
    const __half*, const __half*, const float*, const float*, __half*, __half*, int, int, int);
template __global__ void rotary_embedding_kernel<__half, 128>(
    const __half*, const __half*, const float*, const float*, __half*, __half*, int, int, int);

template __global__ void rotary_embedding_inplace_kernel<__half, 64>(
    __half*, __half*, const float*, const float*, int, int, int);
template __global__ void rotary_embedding_inplace_kernel<__half, 128>(
    __half*, __half*, const float*, const float*, int, int, int);

__global__ void alibi_slopes_kernel(float*, int, int, float);

template __global__ void alibi_add_bias_kernel<__half>(
    __half*, const float*, const int32_t*, const int32_t*, int, int, int, int);

} // namespace kernel_lib
