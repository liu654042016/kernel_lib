#include <torch/extension.h>

// Flash Attention
torch::Tensor flash_attention(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    double scale,
    bool causal,
    double dropout_p,
    uint64_t seed
);

// RMSNorm
torch::Tensor rms_norm(
    torch::Tensor input,
    torch::Tensor weight,
    double eps
);

// LayerNorm
torch::Tensor layer_norm(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps
);

// Rotary Embedding
std::tuple<torch::Tensor, torch::Tensor> rotary_embedding(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor cos,
    torch::Tensor sin
);

// SiLU
torch::Tensor silu(torch::Tensor input);

// GELU
torch::Tensor gelu(torch::Tensor input);

// SwiGLU
torch::Tensor swiglu(
    torch::Tensor x1,
    torch::Tensor x2
);

// KV Cache Update
void kv_cache_update(
    torch::Tensor k_input,
    torch::Tensor v_input,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor positions
);

TORCH_LIBRARY(kernel_lib, m) {
    m.def(
        "flash_attention(Tensor q, Tensor k, Tensor v, float scale, bool causal, float dropout, int seed) -> Tensor"
    );
    m.def(
        "rms_norm(Tensor input, Tensor weight, float eps) -> Tensor"
    );
    m.def(
        "layer_norm(Tensor input, Tensor weight, Tensor? bias, float eps) -> Tensor"
    );
    m.def(
        "rotary_embedding(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)"
    );
    m.def("silu(Tensor input) -> Tensor");
    m.def("gelu(Tensor input) -> Tensor");
    m.def("swiglu(Tensor x1, Tensor x2) -> Tensor");
    
    m.impl("flash_attention", &flash_attention);
    m.impl("rms_norm", &rms_norm);
    m.impl("layer_norm", &layer_norm);
    m.impl("rotary_embedding", &rotary_embedding);
    m.impl("silu", &silu);
    m.impl("gelu", &gelu);
    m.impl("swiglu", &swiglu);
}
