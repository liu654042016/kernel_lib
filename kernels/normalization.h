#pragma once

#include "common.h"

namespace kernel_lib {

// RMSNorm Kernel
template<typename T, int VecSize>
__global__ void rmsnorm_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const float* __restrict__ weight,
    const float eps,
    const int batch_size,
    const int hidden_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    
    __shared__ float rms_smem[256];
    
    if (row >= batch_size) return;
    
    const T* row_ptr = input + row * hidden_size;
    T* out_ptr = output + row * hidden_size;
    
    // Compute sum of squares
    float sum_sq = 0.f;
    for (int i = tid; i < hidden_size; i += block_size * VecSize) {
        #pragma unroll
        for (int v = 0; v < VecSize; v++) {
            float val = __half2float(row_ptr[i + v * block_size]);
            sum_sq += val * val;
        }
    }
    
    // Warp reduction
    sum_sq = warp_reduce_sum(sum_sq);
    
    if (tid % WARP_SIZE == 0) {
        rms_smem[tid / WARP_SIZE] = sum_sq;
    }
    __syncthreads();
    
    // Block-level reduction
    if (tid == 0) {
        sum_sq = 0.f;
        for (int i = 0; i < blockDim.x / WARP_SIZE; i++) {
            sum_sq += rms_smem[i];
        }
        rms_smem[0] = rsqrtf(sum_sq / hidden_size + eps);
    }
    __syncthreads();
    
    float inv_rms = rms_smem[0];
    
    // Normalize and apply weight
    for (int i = tid; i < hidden_size; i += block_size * VecSize) {
        #pragma unroll
        for (int v = 0; v < VecSize; v++) {
            int idx = i + v * block_size;
            float val = __half2float(row_ptr[idx]);
            val *= inv_rms;
            val *= __half2float(weight[idx]);
            out_ptr[idx] = __float2half(val);
        }
    }
}

// Fused RMSNorm with residual addition
template<typename T>
__global__ void rmsnorm_residual_kernel(
    const T* __restrict__ input1,
    const T* __restrict__ input2,
    T* __restrict__ output,
    const float* __restrict__ weight,
    const float eps,
    const int batch_size,
    const int hidden_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    
    __shared__ float sum_sq_smem[256];
    __shared__ float residual_smem[256];
    
    if (row >= batch_size) return;
    
    // Compute sum of squares: sum((x1 + x2)^2)
    float sum_sq = 0.f;
    float residual = 0.f;
    
    for (int i = tid; i < hidden_size; i += block_size) {
        float val1 = __half2float(input1[row * hidden_size + i]);
        float val2 = __half2float(input2[row * hidden_size + i]);
        float val = val1 + val2;
        
        sum_sq += val * val;
        residual += val;
        
        // Store residual for later
        residual_smem[i / block_size] = val;
    }
    
    // Reduction
    sum_sq = warp_reduce_sum(sum_sq);
    residual = warp_reduce_sum(residual);
    
    if (tid % WARP_SIZE == 0) {
        sum_sq_smem[tid / WARP_SIZE] = sum_sq;
    }
    __syncthreads();
    
    if (tid == 0) {
        sum_sq = 0.f;
        for (int i = 0; i < blockDim.x / WARP_SIZE; i++) {
            sum_sq += sum_sq_smem[i];
        }
        float rms = rsqrtf(sum_sq / hidden_size + eps);
        residual_smem[0] = rms;
    }
    __syncthreads();
    
    float inv_rms = residual_smem[0];
    
    // Apply normalization and residual addition
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = residual_smem[i / block_size];
        val *= inv_rms;
        val *= __half2float(weight[i]);
        output[row * hidden_size + i] = __float2half(val);
    }
}

// LayerNorm with optional bias and residual
template<bool HasBias, bool HasResidual, typename T>
__global__ void layernorm_kernel(
    const T* __restrict__ input,
    const T* __restrict__ residual,      // Optional residual input
    T* __restrict__ output,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float eps,
    const int batch_size,
    const int hidden_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    
    __shared__ float mean_smem[256];
    __shared__ float var_smem[256];
    
    if (row >= batch_size) return;
    
    // Compute mean
    float mean = 0.f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = __half2float(input[row * hidden_size + i]);
        if (HasResidual) {
            val += __half2float(residual[row * hidden_size + i]);
        }
        mean += val;
    }
    mean = warp_reduce_sum(mean) / hidden_size;
    
    // Compute variance
    float var = 0.f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = __half2float(input[row * hidden_size + i]);
        if (HasResidual) {
            val += __half2float(residual[row * hidden_size + i]);
        }
        float diff = val - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var) / hidden_size;
    
    float inv_std = rsqrtf(var + eps);
    
    // Normalize and apply affine
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = __half2float(input[row * hidden_size + i]);
        if (HasResidual) {
            val += __half2float(residual[row * hidden_size + i]);
        }
        val = (val - mean) * inv_std;
        
        if (HasBias) {
            val = val * __half2float(weight[i]) + __half2float(bias[i]);
        } else {
            val *= __half2float(weight[i]);
        }
        
        output[row * hidden_size + i] = __float2half(val);
    }
}

} // namespace kernel_lib
