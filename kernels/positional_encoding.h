#pragma once

#include "common.h"
#include <math.h>

namespace kernel_lib {

// RoPE (Rotary Positional Embedding) Kernel
template<typename T, int HeadDim>
__global__ void rotary_embedding_kernel(
    const T* __restrict__ q,              // [seq_len, num_heads, head_dim]
    const T* __restrict__ k,             // [seq_len, num_heads, head_dim]
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    const int seq_len,
    const int num_heads,
    const int offset = 0                 // Position offset (e.g., for KV cache)
) {
    const int seq_id = blockIdx.x;
    const int head_id = blockIdx.y;
    const int tid = threadIdx.x;
    
    if (seq_id >= seq_len) return;
    
    const int pos = seq_id + offset;
    const int head_dim_half = HeadDim / 2;
    
    const T* q_ptr = q + seq_id * num_heads * HeadDim + head_id * HeadDim;
    const T* k_ptr = k + seq_id * num_heads * HeadDim + head_id * HeadDim;
    T* q_out_ptr = q_out + seq_id * num_heads * HeadDim + head_id * HeadDim;
    T* k_out_ptr = k_out + seq_id * num_heads * HeadDim + head_id * HeadDim;
    
    for (int i = tid; i < head_dim_half; i += 32) {
        float cos_val = cos_cache[pos * head_dim_half + i];
        float sin_val = sin_cache[pos * head_dim_half + i];
        
        // Apply rotation to first half of dimensions
        float q0 = __half2float(q_ptr[i]);
        float q1 = __half2float(q_ptr[i + head_dim_half]);
        
        float k0 = __half2float(k_ptr[i]);
        float k1 = __half2float(k_ptr[i + head_dim_half]);
        
        // RoPE formula: [cos, -sin; sin, cos] @ [x0; x1]
        float q_out0 = q0 * cos_val - q1 * sin_val;
        float q_out1 = q0 * sin_val + q1 * cos_val;
        
        float k_out0 = k0 * cos_val - k1 * sin_val;
        float k_out1 = k0 * sin_val + k1 * cos_val;
        
        q_out_ptr[i] = __float2half(q_out0);
        q_out_ptr[i + head_dim_half] = __float2half(q_out1);
        
        k_out_ptr[i] = __float2half(k_out0);
        k_out_ptr[i + head_dim_half] = __float2half(k_out1);
    }
}

// In-place RoPE for inference (modifies in place)
template<typename T, int HeadDim>
__global__ void rotary_embedding_inplace_kernel(
    T* __restrict__ q,
    T* __restrict__ k,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int seq_len,
    const int num_heads,
    const int offset = 0
) {
    const int seq_id = blockIdx.x;
    const int head_id = blockIdx.y;
    const int tid = threadIdx.x;
    
    if (seq_id >= seq_len) return;
    
    const int pos = seq_id + offset;
    const int head_dim_half = HeadDim / 2;
    
    T* q_ptr = q + seq_id * num_heads * HeadDim + head_id * HeadDim;
    T* k_ptr = k + seq_id * num_heads * HeadDim + head_id * HeadDim;
    
    for (int i = tid; i < head_dim_half; i += 32) {
        float cos_val = cos_cache[pos * head_dim_half + i];
        float sin_val = sin_cache[pos * head_dim_half + i];
        
        float q0 = __half2float(q_ptr[i]);
        float q1 = __half2float(q_ptr[i + head_dim_half]);
        float k0 = __half2float(k_ptr[i]);
        float k1 = __half2float(k_ptr[i + head_dim_half]);
        
        // Store original values for in-place computation
        float q_out0 = q0 * cos_val - q1 * sin_val;
        float q_out1 = q0 * sin_val + q1 * cos_val;
        float k_out0 = k0 * cos_val - k1 * sin_val;
        float k_out1 = k0 * sin_val + k1 * cos_val;
        
        q_ptr[i] = __float2half(q_out0);
        q_ptr[i + head_dim_half] = __float2half(q_out1);
        k_ptr[i] = __float2half(k_out0);
        k_ptr[i + head_dim_half] = __float2half(k_out1);
    }
}

// ALiBi (Attention with Linear Biases) slope computation
// ALiBi doesn't need explicit kernel - it's applied during attention computation
// This kernel precomputes the slope values for efficiency
__global__ void alibi_slopes_kernel(
    float* slopes,
    const int num_heads,
    const int num_heads_total,
    const float attention_scale  // Usually 1/sqrt(head_dim)
) {
    const int head_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (head_id >= num_heads) return;
    
    // Compute ALiBi slopes following the paper's formula
    // slopes = (1 / (2^(8 * head_id / num_heads_total)))
    int n = 8 * num_heads_total;
    int rank = head_id;  // Assuming heads are evenly distributed
    
    float slope = powf(2.0f, -(float)rank * 8.0f / n);
    slopes[head_id] = slope * attention_scale;
}

// Apply ALiBi bias to attention scores
template<typename T>
__global__ void alibi_add_bias_kernel(
    T* __restrict__ scores,               // [batch, num_heads, seq_q, seq_k]
    const float* __restrict__ slopes,
    const int32_t* __restrict__ seq_positions_q,
    const int32_t* __restrict__ seq_positions_k,
    const int batch_size,
    const int num_heads,
    const int seq_q,
    const int seq_k
) {
    const int batch = blockIdx.x;
    const int head = blockIdx.y;
    const int row = blockIdx.z * blockDim.y + threadIdx.y;
    
    if (batch >= batch_size || head >= num_heads || row >= seq_q) return;
    
    const int pos_q = seq_positions_q ? seq_positions_q[row] : row;
    const float slope = slopes[head];
    
    T* score_row = scores + (batch * num_heads + head) * seq_q * seq_k + row * seq_k;
    
    for (int col = threadIdx.x; col < seq_k; col += 32) {
        const int pos_k = seq_positions_k ? seq_positions_k[col] : col;
        int distance = pos_q - pos_k;
        
        // ALiBi linear bias: -|distance| * slope
        float bias = -abs(distance) * slope;
        
        float val = __half2float(score_row[col]) + bias;
        score_row[col] = __float2half(val);
    }
}

} // namespace kernel_lib
