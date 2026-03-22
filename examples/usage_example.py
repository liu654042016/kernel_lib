import torch
from kernel_lib.python import (
    FlashAttention, RMSNorm, LayerNorm, FusedLayerNormResidual,
    RotaryEmbedding, ALiBi, 
    SiLU, GELU, SwiGLU, FusedMLP,
    KVCache, SlidingWindowKVCache
)


def example_attention():
    print("=== Flash Attention Example ===")
    batch, seq_len, num_heads, head_dim = 2, 512, 8, 64
    
    q = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
    k = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
    v = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
    
    attn = FlashAttention(num_heads, head_dim, causal=True)
    output, _ = attn(q, k, v)
    
    print(f"Input shape: {q.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output dtype: {output.dtype}")


def example_mlp_block():
    print("\n=== Fused MLP Example ===")
    batch, seq_len, hidden_size = 1, 128, 2048
    
    x = torch.randn(batch, seq_len, hidden_size, device='cuda', dtype=torch.float16)
    
    mlp = FusedMLP(hidden_size, hidden_size * 4, activation='silu').cuda()
    output = mlp(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")


def example_transformer_layer():
    print("\n=== Transformer Layer Example ===")
    batch, seq_len, hidden_size = 1, 256, 2048
    num_heads, head_dim = 16, 128
    
    x = torch.randn(batch, seq_len, hidden_size, device='cuda', dtype=torch.float16)
    
    norm1 = LayerNorm(hidden_size).cuda()
    attn = FlashAttention(num_heads, head_dim, causal=True).cuda()
    mlp = FusedMLP(hidden_size, hidden_size * 4, activation='silu').cuda()
    norm2 = LayerNorm(hidden_size).cuda()
    rope = RotaryEmbedding(head_dim, max_seq_len=512).cuda()
    
    hidden = norm1(x)
    
    q = hidden + torch.randn_like(hidden) * 0.1
    k = hidden + torch.randn_like(hidden) * 0.1
    v = hidden + torch.randn_like(hidden) * 0.1
    
    q = q.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    
    q, k = rope(q, k)
    
    attn_out, _ = attn(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    
    x = x + attn_out.transpose(1, 2).reshape(batch, seq_len, hidden_size)
    
    x = norm2(x, mlp(x))
    
    print(f"Final hidden shape: {x.shape}")


def example_kv_cache():
    print("\n=== KV Cache Example ===")
    batch, num_heads, head_dim = 1, 8, 64
    max_seq_len = 2048
    
    config = KVCacheConfig(batch, num_heads, head_dim, max_seq_len)
    cache = SlidingWindowKVCache(num_heads, head_dim, window_size=512, num_sink_tokens=4)
    
    for step in range(10):
        k = torch.randn(num_heads, 1, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(num_heads, 1, head_dim, device='cuda', dtype=torch.float16)
        
        cache.update(k, v)
        
        cached_k, cached_v = cache.get()
        print(f"Step {step}: cache shape = {cached_k.shape}")


if __name__ == '__main__':
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))
        example_attention()
        example_mlp_block()
        example_transformer_layer()
        example_kv_cache()
    else:
        print("CUDA not available. Run on a GPU machine to see examples.")
