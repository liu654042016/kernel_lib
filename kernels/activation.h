#pragma once

#include "common.h"
#include <math.h>

namespace kernel_lib {

// SiLU / Swish activation: x * sigmoid(x)
template<typename T>
__global__ void silu_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    float sigmoid = 1.0f / (1.0f + expf(-x));  // sigmoid(x)
    float result = x * sigmoid;
    
    output[idx] = __float2half(result);
}

// In-place version
template<typename T>
__global__ void silu_inplace_kernel(
    T* __restrict__ data,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(data[idx]);
    float sigmoid = 1.0f / (1.0f + expf(-x));
    data[idx] = __float2half(x * sigmoid);
}

// GELU approximation (Tanh version, more accurate)
template<typename T>
__global__ void gelu_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    float result = x * cdf;
    
    output[idx] = __float2half(result);
}

// Fast GELU approximation (for inference speed)
template<typename T>
__global__ void gelu_fast_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    float result = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    
    output[idx] = __float2half(result);
}

// SwiGLU activation: SiLU(W1 @ x) * (W2 @ x)
// This is typically fused with the linear layer
template<typename T>
__global__ void swiglu_kernel(
    const T* __restrict__ x1,   // W1 @ input
    const T* __restrict__ x2,   // W2 @ input
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float v1 = __half2float(x1[idx]);
    float v2 = __half2float(x2[idx]);
    
    // SiLU(v1) * v2
    float sigmoid = 1.0f / (1.0f + expf(-v1));
    float result = v1 * sigmoid * v2;
    
    output[idx] = __float2half(result);
}

// Fused GELU + Add + Residual (for transformer blocks)
template<typename T>
__global__ void gelu_add_residual_kernel(
    const T* __restrict__ input1,
    const T* __restrict__ input2,
    const T* __restrict__ residual,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float in1 = __half2float(input1[idx]);
    float in2 = __half2float(input2[idx]);
    float res = residual ? __half2float(residual[idx]) : 0.0f;
    
    // GELU(in1 + in2) + residual
    float sum = in1 + in2;
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608028654f * (sum + 0.044715f * sum * sum * sum)));
    float gelu = sum * cdf;
    
    output[idx] = __float2half(gelu + res);
}

// ReLU activation
template<typename T>
__global__ void relu_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    output[idx] = __float2half(fmaxf(0.0f, x));
}

// Leaky ReLU
template<typename T>
__global__ void leaky_relu_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const float negative_slope,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    float result = x > 0.0f ? x : x * negative_slope;
    output[idx] = __float2half(result);
}

// Tanh activation
template<typename T>
__global__ void tanh_activation_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    output[idx] = __float2half(tanhf(x));
}

// Sigmoid activation
template<typename T>
__global__ void sigmoid_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = __half2float(input[idx]);
    output[idx] = __float2half(1.0f / (1.0f + expf(-x)));
}

} // namespace kernel_lib
