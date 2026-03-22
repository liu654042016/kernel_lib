"""
Kernel Lib - CUDA-accelerated operators for LLM inference and training.

This library provides optimized CUDA kernels for common LLM operations,
with PyTorch integration for seamless usage.

Example:
    >>> import torch
    >>> from kernel_lib import FlashAttention, RMSNorm, RoPE
    >>>
    >>> # Flash Attention
    >>> attn = FlashAttention(num_heads=8, head_dim=64)
    >>> q = torch.randn(1, 10, 8, 64, device='cuda', dtype=torch.float16)
    >>> k = torch.randn(1, 10, 8, 64, device='cuda', dtype=torch.float16)
    >>> v = torch.randn(1, 10, 8, 64, device='cuda', dtype=torch.float16)
    >>> output, _ = attn(q, k, v)
    >>>
    >>> # RMSNorm
    >>> norm = RMSNorm(512)
    >>> x = torch.randn(1, 10, 512, device='cuda', dtype=torch.float16)
    >>> normalized = norm(x)
    >>>
    >>> # Rotary Embedding
    >>> rope = RotaryEmbedding(dim=64, max_seq_len=2048)
    >>> q = torch.randn(1, 10, 8, 64, device='cuda', dtype=torch.float16)
    >>> k = torch.randn(1, 10, 8, 64, device='cuda', dtype=torch.float16)
    >>> q_rot, k_rot = rope(q, k)
"""

__version__ = "0.1.0"

# Import Python wrappers
from .attention import FlashAttention, flash_attention
from .normalization import RMSNorm, LayerNorm, FusedLayerNormResidual, rms_norm, layer_norm
from .positional import RotaryEmbedding, ALiBi, apply_rotary_pos_emb
from .activations import SiLU, GELU, SwiGLU, FusedMLP, silu, gelu, swiglu
from .kv_cache import KVCache, PagedKVCache, SlidingWindowKVCache, KVCacheConfig

__all__ = [
    # Version
    "__version__",
    
    # Attention
    "FlashAttention",
    "flash_attention",
    
    # Normalization
    "RMSNorm",
    "LayerNorm",
    "FusedLayerNormResidual",
    "rms_norm",
    "layer_norm",
    
    # Positional Encoding
    "RotaryEmbedding",
    "ALiBi",
    "apply_rotary_pos_emb",
    
    # Activations
    "SiLU",
    "GELU",
    "SwiGLU",
    "FusedMLP",
    "silu",
    "gelu",
    "swiglu",
    
    # KV Cache
    "KVCache",
    "PagedKVCache",
    "SlidingWindowKVCache",
    "KVCacheConfig",
]
