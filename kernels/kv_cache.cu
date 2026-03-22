#include "kv_cache.h"

namespace kernel_lib {

template __global__ void kv_cache_update_kernel<__half>(
    const __half*, const __half*, __half*, __half*, const int32_t*,
    int, int, int, int, int);

template __global__ void kv_cache_retrieve_kernel<__half, 1024>(
    const __half*, const __half*, __half*, __half*, const int32_t*,
    int, int, int, int, int, int);

template __global__ void paged_kv_cache_update_kernel<__half>(
    const __half*, const __half*, __half*, const KVCacheBlock*, const int32_t*,
    int, int, int, int, int, int);

template __global__ void kv_cache_windowed_update_kernel<__half, 512>(
    const __half*, const __half*, __half*, __half*, const int32_t*,
    int, int, int, int, int);

} // namespace kernel_lib
