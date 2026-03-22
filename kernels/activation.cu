#include "activation.h"

namespace kernel_lib {

template __global__ void silu_kernel<__half>(const __half*, __half*, int);
template __global__ void silu_inplace_kernel<__half>(__half*, int);
template __global__ void gelu_kernel<__half>(const __half*, __half*, int);
template __global__ void gelu_fast_kernel<__half>(const __half*, __half*, int);
template __global__ void swiglu_kernel<__half>(const __half*, const __half*, __half*, int);
template __global__ void relu_kernel<__half>(const __half*, __half*, int);
template __global__ void leaky_relu_kernel<__half>(const __half*, __half*, float, int);
template __global__ void tanh_activation_kernel<__half>(const __half*, __half*, int);
template __global__ void sigmoid_kernel<__half>(const __half*, __half*, int);

template __global__ void gelu_add_residual_kernel<__half>(
    const __half*, const __half*, const __half*, __half*, int);

} // namespace kernel_lib
