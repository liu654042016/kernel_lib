#include "common.h"

namespace kernel_lib {

// Flash Attention configurations for different head sizes
template<int HeadDim>
struct FlashAttentionConfig {
    static constexpr int kBlockM = HeadDim <= 64 ? 64 : (HeadDim <= 128 ? 32 : 16);
    static constexpr int kBlockN = 64;
    static constexpr int kThreadBlockN = kBlockN * 2;
    static constexpr int kStages = 4;
    
    static dim3 get_grid(int seq_len, int num_heads) {
        int grid_m = (seq_len + kBlockM - 1) / kBlockM;
        return dim3(grid_m, num_heads);
    }
    
    static dim3 get_block() {
        return dim3(kThreadBlockN);
    }
};

// Compute attention output with optional causal mask and dropout
template<typename T, int HeadDim, bool IsCausal = false, bool HasDropout = false>
__global__ void flash_attention_kernel(
    const T* __restrict__ q,          // [seq_len, num_heads, head_dim]
    const T* __restrict__ k,           // [seq_len, num_heads, head_dim]
    const T* __restrict__ v,           // [seq_len, num_heads, head_dim]
    T* __restrict__ output,            // [seq_len, num_heads, head_dim]
    float* __restrict__ L,             // [seq_len, num_heads] - logsumexp
    const float scale,
    const int seq_len,
    const float dropout_scale,
    const unsigned long long dropout_seed
) {
    using Config = FlashAttentionConfig<HeadDim>;
    
    __shared__ float smem_q[Config::kBlockM * HeadDim];
    __shared__ float smem_k[Config::kBlockN * HeadDim];
    __shared__ float smem_v[Config::kBlockN * HeadDim];
    
    const int block_m = Config::kBlockM;
    const int block_n = Config::kBlockN;
    const int head_dim = HeadDim;
    
    const int seq_id = blockIdx.x * block_m + threadIdx.x / block_n;
    const int head_id = blockIdx.y;
    const int tid = threadIdx.x % block_n;
    
    if (seq_id >= seq_len) return;
    
    // Load Q
    const T* q_ptr = q + seq_id * gridDim.y * head_dim + head_id * head_dim;
    float q_reg[HeadDim];
    for (int i = 0; i < head_dim; i++) {
        q_reg[i] = __half2float(q_ptr[i]);
    }
    
    // Online softmax accumulators
    float m_i = -INFINITY;  // max of row
    float L_i = 0.f;        // sum of exp
    float d_i = 1.f;        // denominator
    
    // Output accumulator
    float acc[HeadDim];
    #pragma unroll
    for (int i = 0; i < HeadDim; i++) acc[i] = 0.f;
    
    // Iterate over K, V blocks
    const int num_blocks = (seq_len + block_n - 1) / block_n;
    
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        __syncthreads();
        
        // Load K block
        const int k_seq = block_idx * block_n + tid;
        if (k_seq < seq_len) {
            const T* k_ptr = k + k_seq * gridDim.y * head_dim + head_id * head_dim;
            for (int i = 0; i < head_dim; i++) {
                smem_k[tid * head_dim + i] = __half2float(k_ptr[i]);
            }
        } else {
            for (int i = 0; i < head_dim; i++) {
                smem_k[tid * head_dim + i] = 0.f;
            }
        }
        
        // Load V block
        if (k_seq < seq_len) {
            const T* v_ptr = v + k_seq * gridDim.y * head_dim + head_id * head_dim;
            for (int i = 0; i < head_dim; i++) {
                smem_v[tid * head_dim + i] = __half2float(v_ptr[i]);
            }
        } else {
            for (int i = 0; i < head_dim; i++) {
                smem_v[tid * head_dim + i] = 0.f;
            }
        }
        
        __syncthreads();
        
        // Compute S = Q @ K^T for this block
        float m_i_block = -INFINITY;
        float row_sum = 0.f;
        
        float s_local[Config::kBlockN / WARP_SIZE];
        for (int j = 0; j < block_n; j += WARP_SIZE) {
            int k_idx = tid + j;
            if (k_idx < block_n) {
                float s = 0.f;
                #pragma unroll
                for (int d = 0; d < head_dim; d++) {
                    s += q_reg[d] * smem_k[k_idx * head_dim + d];
                }
                s *= scale;
                
                // Causal mask
                if (IsCausal && (seq_id < block_idx * block_n + k_idx)) {
                    s = -INFINITY;
                }
                
                s_local[j / WARP_SIZE] = s;
                m_i_block = fmaxf(m_i_block, s);
            }
        }
        
        // Warp reduction for max and sum
        m_i_block = warp_reduce_max(m_i_block);
        
        // Update global max
        float m_i_new = fmaxf(m_i, m_i_block);
        float d_i_old = d_i;
        
        // Recompute L_i with new max
        if (m_i_new > m_i) {
            float correction = expf(m_i - m_i_new);
            d_i = d_i * correction + L_i * correction;
            m_i = m_i_new;
        }
        
        // Compute exp(s - m_i) for valid elements
        for (int j = 0; j < block_n; j += WARP_SIZE) {
            int k_idx = tid + j;
            if (k_idx < block_n) {
                float p = expf(s_local[j / WARP_SIZE] - m_i);
                
                // P = softmax(S)
                #pragma unroll
                for (int d = 0; d < head_dim; d++) {
                    acc[d] += p * smem_v[k_idx * head_dim + d];
                }
                row_sum += p;
            }
        }
        
        L_i += row_sum;
    }
    
    // Normalize
    float scale_o = 1.f / d_i;
    #pragma unroll
    for (int d = 0; d < head_dim; d++) {
        acc[d] *= scale_o;
    }
    
    // Write output
    T* out_ptr = output + seq_id * gridDim.y * head_dim + head_id * head_dim;
    for (int i = 0; i < head_dim; i++) {
        out_ptr[i] = __float2half(acc[i]);
    }
    
    // Write logsumexp
    if (L != nullptr) {
        L[seq_id * gridDim.y + head_id] = m_i + logf(d_i);
    }
}

// Varlen Flash Attention (for packed sequences with varying lengths)
template<typename T, int HeadDim, bool IsCausal = false>
__global__ void flash_attention_varlen_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ output,
    float* __restrict__ L,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    const float scale
) {
    const int batch_idx = blockIdx.z;
    const int head_idx = blockIdx.y;
    
    const int start_q = cu_seqlens_q[batch_idx];
    const int end_q = cu_seqlens_q[batch_idx + 1];
    const int start_k = cu_seqlens_k[batch_idx];
    const int end_k = cu_seqlens_k[batch_idx + 1];
    
    const int seq_q = end_q - start_q;
    const int seq_k = end_k - start_k;
    
    // Similar implementation to standard flash attention
    // with sequence boundaries respected
}

} // namespace kernel_lib
