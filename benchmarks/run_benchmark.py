import torch
import time
import argparse
from kernel_lib.python.attention import FlashAttention, flash_attention
from kernel_lib.python.normalization import RMSNorm, LayerNorm
from kernel_lib.python.positional import RotaryEmbedding
from kernel_lib.python.activations import FusedMLP
from kernel_lib.python.kv_cache import KVCache, SlidingWindowKVCache, KVCacheConfig


def benchmark_flash_attention(batch, seq_len, num_heads, head_dim, num_iters=100, warmup=10):
    device = 'cuda'
    dtype = torch.float16
    
    q = torch.randn(batch, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    
    attn = FlashAttention(num_heads, head_dim, causal=True)
    attn = attn.to(device)
    
    torch.cuda.synchronize()
    
    for _ in range(warmup):
        _ = attn(q, k, v)
    torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(num_iters):
        _ = attn(q, k, v)
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time = (end - start) / num_iters * 1000
    return avg_time


def benchmark_normalization(batch, seq_len, hidden, num_iters=100, warmup=10):
    device = 'cuda'
    dtype = torch.float16
    
    x = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    
    norm = RMSNorm(hidden).to(device)
    
    torch.cuda.synchronize()
    
    for _ in range(warmup):
        _ = norm(x)
    torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(num_iters):
        _ = norm(x)
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time = (end - start) / num_iters * 1000
    return avg_time


def benchmark_mlp(batch, seq_len, hidden, num_iters=100, warmup=10):
    device = 'cuda'
    dtype = torch.float16
    
    x = torch.randn(batch, seq_len, hidden, device=device, dtype=dtype)
    
    mlp = FusedMLP(hidden, hidden * 4, activation='silu').to(device)
    
    torch.cuda.synchronize()
    
    for _ in range(warmup):
        _ = mlp(x)
    torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(num_iters):
        _ = mlp(x)
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time = (end - start) / num_iters * 1000
    return avg_time


def benchmark_rotary(batch, seq_len, num_heads, head_dim, num_iters=100, warmup=10):
    device = 'cuda'
    dtype = torch.float16
    
    q = torch.randn(batch, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    
    rope = RotaryEmbedding(head_dim, max_seq_len=seq_len * 2).to(device)
    
    torch.cuda.synchronize()
    
    for _ in range(warmup):
        _ = rope(q, k)
    torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(num_iters):
        _ = rope(q, k)
    torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time = (end - start) / num_iters * 1000
    return avg_time


def main():
    parser = argparse.ArgumentParser(description='Benchmark kernel_lib operators')
    parser.add_argument('--op', type=str, default='attention', 
                        choices=['attention', 'norm', 'mlp', 'rope', 'all'])
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--iters', type=int, default=100)
    args = parser.parse_args()
    
    num_iters = args.iters
    
    if args.op in ['attention', 'all']:
        print("\n=== Flash Attention ===")
        for seq_len in [128, 512, 1024, 2048]:
            for num_heads, head_dim in [(8, 64), (16, 64), (32, 128)]:
                t = benchmark_flash_attention(args.batch, seq_len, num_heads, head_dim, num_iters)
                tokens_per_sec = args.batch * seq_len / (t / 1000)
                print(f"  seq={seq_len}, heads={num_heads}, dim={head_dim}: {t:.3f} ms, {tokens_per_sec:.0f} tokens/s")
    
    if args.op in ['norm', 'all']:
        print("\n=== RMSNorm ===")
        for hidden in [512, 2048, 4096]:
            t = benchmark_normalization(args.batch, args.seq_len, hidden, num_iters)
            print(f"  hidden={hidden}: {t:.3f} ms")
    
    if args.op in ['mlp', 'all']:
        print("\n=== FusedMLP ===")
        for hidden in [512, 2048, 4096]:
            t = benchmark_mlp(args.batch, args.seq_len, hidden, num_iters)
            print(f"  hidden={hidden}: {t:.3f} ms")
    
    if args.op in ['rope', 'all']:
        print("\n=== Rotary Embedding ===")
        for seq_len in [128, 512, 1024, 2048]:
            t = benchmark_rotary(args.batch, seq_len, 8, 64, num_iters)
            print(f"  seq_len={seq_len}: {t:.3f} ms")


if __name__ == '__main__':
    main()
