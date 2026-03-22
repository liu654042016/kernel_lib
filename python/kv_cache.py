import torch
from torch import Tensor
from typing import Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class KVCacheConfig:
    """Configuration for KV Cache."""
    batch_size: int
    num_heads: int
    head_dim: int
    max_seq_len: int
    block_size: int = 16
    num_blocks: Optional[int] = None  # Computed from max_seq_len / block_size


class KVCache(torch.nn.Module):
    """
    Key-Value Cache for efficient autoregressive decoding.
    
    Supports:
    - Static cache (pre-allocated)
    - Paged cache (block-based allocation)
    - Sliding window (for StreamingLLM-style attention)
    
    Args:
        config: KVCacheConfig with cache dimensions
        device: Device to allocate cache on
        dtype: Data type for cache
    """
    
    def __init__(
        self,
        config: KVCacheConfig,
        device='cuda',
        dtype=torch.float16
    ):
        super().__init__()
        self.config = config
        self.device = device
        self.dtype = dtype
        
        # Compute number of blocks if not specified
        if config.num_blocks is None:
            config.num_blocks = (config.max_seq_len + config.block_size - 1) // config.block_size
        
        # Allocate cache tensors
        self.register_buffer(
            'k_cache',
            torch.zeros(
                config.batch_size,
                config.num_heads,
                config.num_blocks,
                config.block_size,
                config.head_dim,
                device=device,
                dtype=dtype
            ),
            persistent=False
        )
        self.register_buffer(
            'v_cache',
            torch.zeros(
                config.batch_size,
                config.num_heads,
                config.num_blocks,
                config.block_size,
                config.head_dim,
                device=device,
                dtype=dtype
            ),
            persistent=False
        )
        
        # Track sequence lengths
        self.register_buffer(
            'seq_lens',
            torch.zeros(config.batch_size, dtype=torch.long, device=device),
            persistent=False
        )
    
    def update(
        self,
        k: Tensor,
        v: Tensor,
        positions: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Update cache with new key-value pairs.
        
        Args:
            k: New keys [..., seq_len, head_dim]
            v: New values [..., seq_len, head_dim]
            positions: Optional positions (default: auto-increment from seq_lens)
            
        Returns:
            Tuple of (cached_k, cached_v) for the full sequence
        """
        batch_size = k.shape[0]
        seq_len = k.shape[-2]
        
        # Get current positions
        if positions is None:
            positions = self.seq_lens.unsqueeze(1) + torch.arange(
                seq_len, device=self.device
            ).unsqueeze(0)
        
        # Update cache
        for b in range(batch_size):
            for h in range(self.config.num_heads):
                for i, pos in enumerate(positions[b]):
                    block_idx = pos // self.config.block_size
                    offset = pos % self.config.block_size
                    
                    self.k_cache[b, h, block_idx, offset] = k[b, h, i]
                    self.v_cache[b, h, block_idx, offset] = v[b, h, i]
        
        # Update sequence lengths
        self.seq_lens = positions.max(dim=1).values + 1
        
        return self.k_cache, self.v_cache
    
    def get(
        self,
        start_pos: int,
        seq_len: int
    ) -> Tuple[Tensor, Tensor]:
        """
        Retrieve cached keys and values up to seq_len.
        
        Args:
            start_pos: Starting position
            seq_len: Number of positions to retrieve
            
        Returns:
            Tuple of (k, v) tensors
        """
        k_out = []
        v_out = []
        
        for pos in range(start_pos, start_pos + seq_len):
            block_idx = pos // self.config.block_size
            offset = pos % self.config.block_size
            
            k_out.append(self.k_cache[:, :, block_idx, offset])
            v_out.append(self.v_cache[:, :, block_idx, offset])
        
        return torch.stack(k_out, dim=2), torch.stack(v_out, dim=2)
    
    def reset(self):
        """Reset cache and sequence lengths."""
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.seq_lens.zero_()


class PagedKVCache(torch.nn.Module):
    """
    Paged KV Cache for memory-efficient inference.
    
    Uses block-based allocation to reduce memory fragmentation
    and enable flexible context lengths.
    
    Args:
        num_heads: Number of attention heads
        head_dim: Dimension of each head
        max_seq_len: Maximum sequence length
        block_size: Size of each cache block (default: 16)
        num_blocks: Total number of cache blocks
        device: Device to allocate on
        dtype: Data type
    """
    
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        max_seq_len: int,
        block_size: int = 16,
        num_blocks: Optional[int] = None,
        device='cuda',
        dtype=torch.float16
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_seq_len = max_seq_len
        
        if num_blocks is None:
            self.num_blocks = (max_seq_len + block_size - 1) // block_size
        else:
            self.num_blocks = num_blocks
        
        # Allocate block pool
        self.register_buffer(
            'block_pool',
            torch.zeros(
                self.num_blocks,
                num_heads,
                block_size,
                head_dim,
                device=device,
                dtype=dtype
            ),
            persistent=False
        )
        
        # Block table: maps logical positions to physical blocks
        self.block_table = torch.full(
            (max_seq_len,), -1, dtype=torch.long, device=device
        )
        self.free_blocks = list(range(self.num_blocks))
    
    def update(
        self,
        k: Tensor,
        v: Tensor,
        positions: Tensor
    ) -> None:
        """
        Update cache with new key-value pairs.
        
        Args:
            k: Keys [..., seq_len, num_heads, head_dim]
            v: Values [..., seq_len, num_heads, head_dim]
            positions: Positions to write to
        """
        seq_len = k.shape[-3]
        
        for i in range(seq_len):
            pos = int(positions[i].item())
            block_idx = int(pos // self.block_size)
            
            if self.block_table[block_idx] == -1:
                if not self.free_blocks:
                    raise RuntimeError("KV cache out of blocks")
                physical_block = self.free_blocks.pop(0)
                self.block_table[block_idx] = physical_block
            
            offset = int(pos % self.block_size)
            physical_block = int(self.block_table[block_idx])
            
            self.block_pool[physical_block, :, offset] = k[..., i, :, :]
            self.block_pool[physical_block, :, offset] = v[..., i, :, :]
    
    def get(
        self,
        start_pos: int,
        seq_len: int
    ) -> Tuple[Tensor, Tensor]:
        """
        Retrieve cached keys and values.
        
        Args:
            start_pos: Starting position
            seq_len: Number of positions
            
        Returns:
            Tuple of (k, v) tensors
        """
        k_out = []
        v_out = []
        
        for pos in range(start_pos, start_pos + seq_len):
            block_idx = pos // self.block_size
            physical_block = self.block_table[block_idx]
            
            if physical_block == -1:
                # Position not in cache
                k_out.append(torch.zeros(
                    self.num_heads, self.head_dim,
                    device=self.block_pool.device,
                    dtype=self.block_pool.dtype
                ))
                v_out.append(torch.zeros_like(k_out[-1]))
            else:
                offset = pos % self.block_size
                k_out.append(self.block_pool[physical_block, :, offset])
                v_out.append(self.block_pool[physical_block, :, offset])
        
        return torch.stack(k_out, dim=0), torch.stack(v_out, dim=0)
    
    def reset(self):
        """Reset cache."""
        self.block_pool.zero_()
        self.block_table.fill_(-1)
        self.free_blocks = list(range(self.num_blocks))


class SlidingWindowKVCache(torch.nn.Module):
    """
    Sliding window KV Cache for StreamingLLM-style attention.
    
    Only keeps the most recent `window_size` tokens in cache,
    plus a set of sink tokens for stable attention patterns.
    
    Args:
        num_heads: Number of attention heads
        head_dim: Dimension of each head
        window_size: Size of sliding window
        num_sink_tokens: Number of initial tokens to always keep (default: 4)
        device: Device
        dtype: Data type
    """
    
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        window_size: int,
        num_sink_tokens: int = 4,
        device='cuda',
        dtype=torch.float16
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.num_sink_tokens = num_sink_tokens
        self.total_size = window_size + num_sink_tokens
        
        self.register_buffer(
            'k_cache',
            torch.zeros(num_heads, self.total_size, head_dim, device=device, dtype=dtype),
            persistent=False
        )
        self.register_buffer(
            'v_cache',
            torch.zeros(num_heads, self.total_size, head_dim, device=device, dtype=dtype),
            persistent=False
        )
    
    def update(self, k: Tensor, v: Tensor) -> None:
        """
        Update cache with new key-value pairs.
        
        Args:
            k: Keys [num_heads, seq_len, head_dim]
            v: Values [num_heads, seq_len, head_dim]
        """
        seq_len = k.shape[1]
        
        if seq_len == 0:
            return
        
        # Shift existing window content (keep sink tokens)
        if seq_len > 0:
            # Shift window: evict oldest tokens
            shift = seq_len
            self.k_cache[:, self.num_sink_tokens:-shift] = self.k_cache[:, self.num_sink_tokens+shift:]
            self.v_cache[:, self.num_sink_tokens:-shift] = self.v_cache[:, self.num_sink_tokens+shift:]
        
        # Write new tokens at the end
        self.k_cache[:, -seq_len:] = k
        self.v_cache[:, -seq_len:] = v
    
    def get(self) -> Tuple[Tensor, Tensor]:
        """Get all cached keys and values."""
        return self.k_cache, self.v_cache
    
    def reset(self):
        """Reset cache."""
        self.k_cache.zero_()
        self.v_cache.zero_()
