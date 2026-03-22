#include "linear_fused.h"

namespace kernel_lib {

template __global__ void fp8_linear_kernel<__half>(
    const __half*, const __half*, float, float, __half*, float, int, int, int);
template __global__ void int8_linear_kernel<true, true>(
    const int8_t*, const int8_t*, const float*, const float*, const __half*, __half*, float, int, int, int);
template __global__ void int8_linear_kernel<true, false>(
    const int8_t*, const int8_t*, const float*, const float*, const __half*, __half*, float, int, int, int);
template __global__ void int8_linear_kernel<false, true>(
    const int8_t*, const int8_t*, const float*, const float*, const __half*, __half*, float, int, int, int);
template __global__ void int8_linear_kernel<false, false>(
    const int8_t*, const int8_t*, const float*, const float*, const __half*, __half*, float, int, int, int);

template __global__ void moe_routing_kernel<2>(
    const float*, const float*, float*, int*, float*, float, int, int, int);
template __global__ void moe_routing_kernel<4>(
    const float*, const float*, float*, int*, float*, float, int, int, int);

} // namespace kernel_lib
