import torch
import pytest
import math
from kernel_lib.python.attention import FlashAttention, flash_attention
from kernel_lib.python.normalization import RMSNorm, LayerNorm, rms_norm, layer_norm
from kernel_lib.python.positional import RotaryEmbedding, ALiBi
from kernel_lib.python.activations import SiLU, GELU, SwiGLU, FusedMLP, silu, gelu
from kernel_lib.python.kv_cache import KVCache, PagedKVCache, SlidingWindowKVCache, KVCacheConfig


class TestFlashAttention:
    def test_basic_attention(self):
        batch, seq_len, num_heads, head_dim = 2, 16, 8, 64
        q = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        
        attn = FlashAttention(num_heads, head_dim, causal=False)
        output, _ = attn(q, k, v)
        
        assert output.shape == (batch, seq_len, num_heads, head_dim)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_causal_attention(self):
        batch, seq_len, num_heads, head_dim = 1, 8, 4, 32
        q = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        
        attn = FlashAttention(num_heads, head_dim, causal=True)
        output, _ = attn(q, k, v)
        
        assert output.shape == (batch, seq_len, num_heads, head_dim)
    
    def test_functional_interface(self):
        batch, seq_len, num_heads, head_dim = 1, 8, 4, 32
        q = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(batch, num_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
        
        output = flash_attention(q, k, v, causal=True)
        
        assert output.shape == (batch, num_heads, seq_len, head_dim)


class TestNormalization:
    def test_rmsnorm(self):
        batch, seq_len, hidden = 2, 16, 128
        x = torch.randn(batch, seq_len, hidden, device='cuda', dtype=torch.float16)
        
        norm = RMSNorm(hidden)
        output = norm(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
    
    def test_layernorm(self):
        batch, seq_len, hidden = 2, 16, 128
        x = torch.randn(batch, seq_len, hidden, device='cuda', dtype=torch.float16)
        
        norm = LayerNorm(hidden)
        output = norm(x)
        
        assert output.shape == x.shape
    
    def test_functional_rmsnorm(self):
        hidden = 64
        x = torch.randn(4, 128, device='cuda', dtype=torch.float16)
        weight = torch.ones(hidden, device='cuda', dtype=torch.float16)
        
        output = rms_norm(x, weight)
        
        assert output.shape == x.shape


class TestPositionalEncoding:
    def test_rotary_embedding(self):
        batch, seq_len, num_heads, head_dim = 1, 16, 8, 64
        q = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, seq_len, num_heads, head_dim, device='cuda', dtype=torch.float16)
        
        rope = RotaryEmbedding(head_dim, max_seq_len=32)
        q_rot, k_rot = rope(q, k)
        
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
    
    def test_alibi(self):
        batch, num_heads, seq_len = 1, 8, 16
        scores = torch.randn(batch, num_heads, seq_len, seq_len, device='cuda', dtype=torch.float16)
        
        alibi = ALiBi(num_heads)
        output = alibi(scores)
        
        assert output.shape == scores.shape


class TestActivations:
    def test_silu(self):
        x = torch.randn(32, 64, device='cuda', dtype=torch.float16)
        silu_module = SiLU()
        output = silu_module(x)
        
        expected = x * torch.sigmoid(x)
        assert torch.allclose(output, expected.to(torch.float16), atol=1e-2)
    
    def test_gelu(self):
        x = torch.randn(32, 64, device='cuda', dtype=torch.float16)
        gelu_module = GELU()
        output = gelu_module(x)
        
        expected = torch.nn.functional.gelu(x)
        assert torch.allclose(output, expected, atol=1e-2)
    
    def test_fused_mlp(self):
        batch, seq_len, hidden = 2, 16, 256
        x = torch.randn(batch, seq_len, hidden, device='cuda', dtype=torch.float16)
        
        mlp = FusedMLP(hidden, hidden * 4, activation='silu')
        output = mlp(x)
        
        assert output.shape == x.shape


class TestKVCache:
    def test_basic_kv_cache(self):
        batch, num_heads, head_dim, max_seq = 1, 8, 64, 32
        
        config = KVCacheConfig(batch, num_heads, head_dim, max_seq)
        cache = KVCache(config)
        
        k = torch.randn(batch, num_heads, 4, head_dim, device='cuda', dtype=torch.float16)
        v = torch.randn(batch, num_heads, 4, head_dim, device='cuda', dtype=torch.float16)
        
        cache.update(k, v)
        
        assert cache.seq_lens[0] == 4
    
    def test_paged_kv_cache(self):
        cache = PagedKVCache(num_heads=8, head_dim=64, max_seq_len=1024)
        
        k = torch.randn(1, 4, 8, 64, device='cuda', dtype=torch.float16)
        v = torch.randn(1, 4, 8, 64, device='cuda', dtype=torch.float16)
        positions = torch.tensor([0, 1, 2, 3], device='cuda')
        
        cache.update(k, v, positions)
    
    def test_sliding_window_cache(self):
        cache = SlidingWindowKVCache(num_heads=8, head_dim=64, window_size=16)
        
        k = torch.randn(8, 4, 64, device='cuda', dtype=torch.float16)
        v = torch.randn(8, 4, 64, device='cuda', dtype=torch.float16)
        
        cache.update(k, v)
        
        k_out, v_out = cache.get()
        assert k_out.shape == (8, 20, 64)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
