#include "normalization.h"

namespace kernel_lib {

template __global__ void rmsnorm_kernel<__half, 2>(const __half*, __half*, const float*, float, int, int);
template __global__ void rmsnorm_kernel<__half, 4>(const __half*, __half*, const float*, float, int, int);
template __global__ void rmsnorm_kernel<__half, 8>(const __half*, __half*, const float*, float, int, int);

template __global__ void rmsnorm_residual_kernel<__half>(
    const __half*, const __half*, __half*, const float*, float, int, int);

template __global__ void layernorm_kernel<true, true, __half>(
    const __half*, const __half*, __half*, const float*, const float*, float, int, int);
template __global__ void layernorm_kernel<true, false, __half>(
    const __half*, const __half*, __half*, const float*, const float*, float, int, int);
template __global__ void layernorm_kernel<false, true, __half>(
    const __half*, const __half*, __half*, const float*, const float*, float, int, int);
template __global__ void layernorm_kernel<false, false, __half>(
    const __half*, const __half*, __half*, const float*, const float*, float, int, int);

} // namespace kernel_lib
