#pragma once

#include "common.h"

namespace kernel_lib {

// Fused Linear Layer Configurations
template<int Cols, int Arch>
struct FusedLinearConfig {
    static constexpr int kBlockSizeX = 64;
    static constexpr int kBlockSizeY = Cols <= 256 ? 32 : 16;
    static constexpr int kWarpSize = 32;
    static constexpr bool use_tensor_core = Cols >= 64;
};

// FP8 Linear with per-tensor quantization
template<typename T>
__global__ void fp8_linear_kernel(
    const __half* __restrict__ input,    // [batch, in_features]
    const __half* __restrict__ weight,   // [out_features, in_features]
    const float input_scale,
    const float weight_scale,
    __half* __restrict__ output,         // [batch, out_features]
    const float output_scale_inv,
    const int batch,
    const int in_features,
    const int out_features
) {
    using Config = FusedLinearConfig<128, 90>;
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    
    const int row = bx * Config::kBlockSizeY + tid;
    
    __shared__ float weight_smem[Config::kBlockSizeY * 128];
    __shared__ float input_smem[Config::kBlockSizeY * 128];
    
    float acc[Config::kBlockSizeY / 32] = {0.f};
    
    const int num_warps = Config::kBlockSizeY / 32;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    
    // Iterate over input features in blocks
    for (int k = 0; k < in_features; k += 128) {
        __syncthreads();
        
        // Load weight tile
        const int weight_cols = min(128, out_features - by * Config::kBlockSizeY);
        for (int i = 0; i < Config::kBlockSizeY; i += 32) {
            int row_idx = by * Config::kBlockSizeY + i + lane_id;
            int col_idx = k + warp_id * 4;
            if (row_idx < out_features && col_idx < in_features) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    weight_smem[(i + lane_id) * 128 + col_idx + j] = 
                        __half2float(weight[row_idx * in_features + col_idx + j]);
                }
            }
        }
        
        // Load input tile
        if (row < batch) {
            for (int i = 0; i < 128; i += 32) {
                int col_idx = k + i + lane_id;
                if (col_idx < in_features) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        input_smem[(warp_id * 4 + j) * 128 + col_idx] =
                            __half2float(input[row * in_features + col_idx]);
                    }
                }
            }
        }
        
        __syncthreads();
        
        // Compute partial results
        for (int i = 0; i < 128; i++) {
            float inp_val = input_smem[warp_id * 128 + i];
            float w_val = weight_smem[lane_id * 128 + i];
            acc[warp_id] += inp_val * w_val;
        }
    }
    
    // Write output
    if (row < batch) {
        const int out_cols = min(Config::kBlockSizeY, out_features - by * Config::kBlockSizeY);
        for (int i = 0; i < out_cols; i++) {
            int col = by * Config::kBlockSizeY + i;
            if (col < out_features) {
                output[row * out_features + col] = __float2half(acc[i / 32] * output_scale_inv);
            }
        }
    }
}

// INT8 Quantized Linear (with per-channel quantization)
template<bool HasBias, bool HasActivation>
__global__ void int8_linear_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ weight,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const float output_scale,
    const int batch,
    const int in_features,
    const int out_features
) {
    extern __shared__ char smem[];
    int8_t* weight_smem = reinterpret_cast<int8_t*>(smem);
    float* input_smem = reinterpret_cast<float*>(smem + 128 * 128);
    
    const int row = blockIdx.x * 64 + threadIdx.x;
    const int col_start = blockIdx.y * 64;
    
    if (row >= batch) return;
    
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    
    // Dequantize and compute
    for (int k = 0; k < (in_features + 127) / 128; k++) {
        // Load weight dequantized with zero-initialization for out-of-bounds
        for (int i = 0; i < 64; i++) {
            int w_row = col_start + i;
            int w_col = k * 128 + threadIdx.y;
            int smem_idx = i * 128 + (w_col - k * 128);
            
            if (w_row < out_features && w_col < in_features) {
                float w_val = static_cast<float>(weight[w_row * in_features + w_col]) * 
                              weight_scale[w_row];
                weight_smem[smem_idx] = w_val;
            } else {
                weight_smem[smem_idx] = 0.0f;
            }
        }
        
        __syncthreads();
        
        // Load input and multiply
        for (int i = 0; i < 128; i++) {
            int inp_col = k * 128 + i;
            if (inp_col < in_features) {
                float inp_val = static_cast<float>(input[row * in_features + inp_col]) * 
                               input_scale[0];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j] += inp_val * weight_smem[j * 32 + i];
                }
            }
        }
        
        __syncthreads();
    }
    
    // Apply bias and activation
    if (HasBias) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int col = col_start + i * 32 + threadIdx.x % 32;
            if (col < out_features) {
                acc[i] += bias[col];
            }
        }
    }
    
    if (HasActivation) {
        // Apply SiLU
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i] = acc[i] * (1.f / (1.f + expf(-acc[i])));
        }
    }
    
    // Store output
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int col = col_start + i * 32 + threadIdx.x % 32;
        if (col < out_features) {
            output[row * out_features + col] = __float2half(acc[i] * output_scale);
        }
    }
}

// MoE Routing Kernel (Top-K gating)
template<int TopK>
__global__ void moe_routing_kernel(
    const float* __restrict__ hidden_states,
    const float* __restrict__ gate_weight,
    float* __restrict__ logits,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int num_experts,
    const int batch_size,
    const int hidden_dim,
    const float temperature
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    
    if (row >= batch_size) return;
    
    // Compute gate logits: logits = hidden @ gate_weight^T
    __shared__ float s_hid[128];
    __shared__ float s_gate[128 * 16];
    
    float local_sum = 0.f;
    for (int i = 0; i < hidden_dim; i += 128) {
        s_hid[tid] = hidden_states[row * hidden_dim + i + tid];
        
        for (int e = 0; e < num_experts && e < 16; e++) {
            s_gate[e * 128 + tid] = gate_weight[e * hidden_dim + i + tid];
        }
        __syncthreads();
        
        for (int e = 0; e < num_experts && e < 16; e++) {
            local_sum += s_hid[tid] * s_gate[e * 128 + tid];
        }
        __syncthreads();
    }
    
    logits[row * num_experts + tid] = local_sum / temperature;
    __syncthreads();
    
    // Top-K selection - each thread finds one of the TopK experts
    if (tid < TopK) {
        // For top-1 (tid == 0), find the max
        // For top-2+ (tid > 0), find the next largest excluding previously selected
        float threshold = -INFINITY;
        
        // Collect previously selected expert indices
        int selected[TopK];
        #pragma unroll
        for (int i = 0; i < TopK; i++) {
            if (i < tid) {
                selected[i] = topk_indices[row * TopK + i];
            } else {
                selected[i] = -1;
            }
        }
        
        // Find the best expert not already selected
        float best_val = -INFINITY;
        int best_idx = -1;
        for (int e = 0; e < num_experts; e++) {
            float val = logits[row * num_experts + e];
            
            // Check if this expert is already selected
            bool already_selected = false;
            #pragma unroll
            for (int i = 0; i < TopK; i++) {
                if (i < tid && selected[i] == e) {
                    already_selected = true;
                    break;
                }
            }
            
            if (!already_selected && val > best_val) {
                best_val = val;
                best_idx = e;
            }
        }
        
        topk_indices[row * TopK + tid] = best_idx;
        topk_weights[row * TopK + tid] = expf(best_val);
    }
}

} // namespace kernel_lib
