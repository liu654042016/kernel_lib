#pragma once

#include "common.h"

namespace kernel_lib {

// KV Cache update kernel
// Copies new keys/values to cache and handles eviction if needed
template<typename T>
__global__ void kv_cache_update_kernel(
    const T* __restrict__ k_input,       // [batch, num_heads, seq_len, head_dim]
    const T* __restrict__ v_input,
    T* __restrict__ k_cache,             // [batch, num_heads, max_seq_len, head_dim]
    T* __restrict__ v_cache,
    const int32_t* __restrict__ positions,  // Position indices
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int max_seq_len,
    const int head_dim
) {
    const int batch = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    
    if (batch >= batch_size || head >= num_heads) return;
    
    const int cache_offset_base = (batch * num_heads + head) * max_seq_len * head_dim;
    const int input_offset_base = (batch * num_heads + head) * seq_len * head_dim;
    
    // Process each element in the sequence
    for (int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
        int cache_pos = positions ? positions[seq_idx] : seq_idx;
        
        if (cache_pos >= max_seq_len) continue;  // Skip if cache is full
        
        const T* k_in = k_input + input_offset_base + seq_idx * head_dim;
        const T* v_in = v_input + input_offset_base + seq_idx * head_dim;
        
        T* k_out = k_cache + cache_offset_base + cache_pos * head_dim;
        T* v_out = v_cache + cache_offset_base + cache_pos * head_dim;
        
        for (int dim = tid; dim < head_dim; dim += 32) {
            k_out[dim] = k_in[dim];
            v_out[dim] = v_in[dim];
        }
    }
}

// KV Cache retrieval for attention
template<typename T, int MaxSeqLen>
__global__ void kv_cache_retrieve_kernel(
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    T* __restrict__ k_output,
    T* __restrict__ v_output,
    const int32_t* __restrict__ positions,
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int max_seq_len,
    const int head_dim
) {
    const int batch = blockIdx.x;
    const int head = blockIdx.y;
    const int seq_idx = blockIdx.z;
    const int dim = threadIdx.x;
    
    if (batch >= batch_size || head >= num_heads || seq_idx >= seq_len) return;
    
    int cache_pos = positions ? positions[seq_idx] : seq_idx;
    
    const int cache_offset = (batch * num_heads + head) * max_seq_len * head_dim;
    const int out_offset = (batch * num_heads + head) * seq_len * head_dim;
    
    const T* k_cache_ptr = k_cache + cache_offset + cache_pos * head_dim;
    const T* v_cache_ptr = v_cache + cache_offset + cache_pos * head_dim;
    
    T* k_out = k_output + out_offset + seq_idx * head_dim;
    T* v_out = v_output + out_offset + seq_idx * head_dim;
    
    for (int d = dim; d < head_dim; d += 32) {
        k_out[d] = k_cache_ptr[d];
        v_out[d] = v_cache_ptr[d];
    }
}

// Paged KV Cache block lookup
struct KVCacheBlock {
    int32_t physical_block_idx;
    int32_t offset;
};

template<typename T>
__global__ void paged_kv_cache_update_kernel(
    const T* __restrict__ k_input,
    const T* __restrict__ v_input,
    T* __restrict__ k_cache_pool,         // [num_blocks, block_size, num_heads, head_dim]
    const KVCacheBlock* __restrict__ block_table,
    const int32_t* __restrict__ positions,
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int block_size,
    const int num_blocks,
    const int head_dim
) {
    const int batch = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    
    if (batch >= batch_size || head >= num_heads) return;
    
    for (int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
        int global_pos = positions ? positions[seq_idx] : seq_idx;
        int block_idx = global_pos / block_size;
        int intra_block_offset = global_pos % block_size;
        
        const KVCacheBlock& block = block_table[batch * num_blocks + block_idx];
        int phys_block = block.physical_block_idx;
        int cache_offset = (phys_block * block_size + block.offset + intra_block_offset) * 
                          num_heads * head_dim + head * head_dim;
        
        const T* k_in = k_input + (batch * num_heads + head) * seq_len * head_dim + seq_idx * head_dim;
        const T* v_in = v_input + (batch * num_heads + head) * seq_len * head_dim + seq_idx * head_dim;
        
        T* k_out = k_cache_pool + cache_offset;
        T* v_out = v_cache_pool + cache_offset;
        
        for (int d = tid; d < head_dim; d += 32) {
            k_out[d] = k_in[d];
            v_out[d] = v_in[d];
        }
    }
}

// KV Cache eviction for sliding window attention
template<typename T, int WindowSize>
__global__ void kv_cache_windowed_update_kernel(
    const T* __restrict__ k_input,
    const T* __restrict__ v_input,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int max_seq_len,
    const int head_dim
) {
    const int batch = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    
    if (batch >= batch_size || head >= num_heads) return;
    
    for (int seq_idx = 0; seq_idx < seq_len; seq_idx++) {
        int global_pos = positions ? positions[seq_idx] : seq_idx;
        
        // Calculate which positions are still valid
        int window_start = max(0, global_pos - WindowSize + 1);
        int cache_slot = global_pos % WindowSize;
        
        const int cache_base = (batch * num_heads + head) * WindowSize * head_dim;
        
        // Evict old entries by overwriting (they'll naturally be ignored)
        T* k_slot = k_cache + cache_base + cache_slot * head_dim;
        T* v_slot = v_cache + cache_base + cache_slot * head_dim;
        
        const T* k_in = k_input + (batch * num_heads + head) * seq_len * head_dim + seq_idx * head_dim;
        const T* v_in = v_input + (batch * num_heads + head) * seq_len * head_dim + seq_idx * head_dim;
        
        for (int d = tid; d < head_dim; d += 32) {
            k_slot[d] = k_in[d];
            v_slot[d] = v_in[d];
        }
    }
}

} // namespace kernel_lib
