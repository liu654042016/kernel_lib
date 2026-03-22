#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <cstdint>
#include <cstdio>

#define WARP_SIZE 32
#define MAX_THREADS_PER_BLOCK 1024

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, dt) TORCH_CHECK(x.scalar_type() == dt, #x " must be " #dt)
#define CHECK_DIM(x, d) TORCH_CHECK(x.dim() == d, #x " must have " #d " dimensions")

namespace kernel_lib {

// Type traits for different precisions
template<typename T>
struct TypeTraits {};

template<>
struct TypeTraits<__half> {
    using accum_t = float;
    static constexpr int vec_size = 2;
    static constexpr cudaDataType_t cuda_type = CUDA_R_16F;
};

template<>
struct TypeTraits<__nv_bfloat16> {
    using accum_t = float;
    static constexpr int vec_size = 2;
    static constexpr cudaDataType_t cuda_type = CUDA_R_16BF;
};

template<>
struct TypeTraits<float> {
    using accum_t = float;
    static constexpr int vec_size = 4;
    static constexpr cudaDataType_t cuda_type = CUDA_R_32F;
};

template<>
struct TypeTraits<double> {
    using accum_t = double;
    static constexpr int vec_size = 2;
    static constexpr cudaDataType_t cuda_type = CUDA_R_64F;
};

// Utility for kernel launch
template<typename F>
cudaError_t launch_kernel(F func, dim3 grid, dim3 block, size_t shared_mem, cudaStream_t stream) {
    return func<<<grid, block, shared_mem, stream>>>();
}

__device__ inline float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ inline float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

template<typename T>
__device__ inline T clamp(T val, T min_val, T max_val) {
    return fminf(fmaxf(val, min_val), max_val);
}

// Vectorized memory access
template<typename T, int N>
struct alignas(sizeof(T) * N) Vec {
    T data[N];
};

template<int N>
__device__ inline void load_vectorized(const float* src, float* dst, int tid) {
    Vec<float, N>* vec_src = reinterpret_cast<Vec<float, N>*>(const_cast<float*>(src));
    Vec<float, N>* vec_dst = reinterpret_cast<Vec<float, N>*>(dst);
    vec_dst[tid] = vec_src[tid];
}

template<int N>
__device__ inline void store_vectorized(float* dst, const float* src, int tid) {
    Vec<float, N>* vec_src = reinterpret_cast<Vec<float, N>*>(const_cast<float*>(src));
    Vec<float, N>* vec_dst = reinterpret_cast<Vec<float, N>*>(dst);
    vec_dst[tid] = vec_src[tid];
}

} // namespace kernel_lib
