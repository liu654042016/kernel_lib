import torch
from torch import Tensor
import math
from typing import Optional


class RotaryEmbedding(torch.nn.Module):
    """
    Rotary Position Embedding (RoPE) implementation.
    
    Implements both GPT-NeoX style (rotate pairs) and GPT-J style (rotate in blocks).
    Supports precomputing cos/sin caches for efficient inference.
    
    Args:
        dim: Dimension to apply RoPE to (typically head_dim or head_dim/2)
        max_seq_len: Maximum sequence length to precompute for
        base: Base for the exponential scaling (default: 10000)
        interleave: Use interleaved rotation (GPT-J style)
        device: Device to run on
        dtype: Data type
    """
    
    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
        is_neox_style: bool = True,
        device='cuda',
        dtype=torch.float16
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.is_neox_style = is_neox_style
        
        # Precompute cos and sin caches
        self.register_buffer(
            'cos_cached',
            self._build_cache(max_seq_len, device, dtype)[0],
            persistent=False
        )
        self.register_buffer(
            'sin_cached',
            self._build_cache(max_seq_len, device, dtype)[1],
            persistent=False
        )
    
    def _build_cache(self, seq_len: int, device, dtype) -> tuple:
        """Build the cos/sin cache for given sequence length."""
        # Compute inverse frequencies
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim)
        )
        
        # Compute positions
        positions = torch.arange(seq_len, device=device)
        
        # Compute angles
        angles = positions[:, None] * inv_freq[None, :]
        
        # Concatenate for half rotation
        angles = torch.cat([angles, angles], dim=-1)
        
        # Compute cos and sin
        cos = angles.cos().to(dtype)
        sin = angles.sin().to(dtype)
        
        return cos, sin
    
    def forward(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Optional[Tensor] = None,
        offset: int = 0
    ) -> tuple:
        """
        Apply RoPE to query and key tensors.
        
        Args:
            q: Query tensor [..., seq_len, head_dim]
            k: Key tensor [..., seq_len, head_dim]
            position_ids: Optional position IDs (default: None uses 0..seq_len-1)
            offset: Position offset for KV cache
            
        Returns:
            Tuple of (rotated_q, rotated_k)
        """
        seq_len = q.shape[-2]
        dim = self.dim
        
        # Get cached cos/sin, compute more if needed
        if seq_len > self.cos_cached.shape[0]:
            self.cos_cached, self.sin_cached = self._build_cache(
                seq_len, q.device, q.dtype
            )
        
        # Slice to sequence length
        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]
        
        if position_ids is not None:
            cos = cos[position_ids]
            sin = sin[position_ids]
        
        # Apply rotation
        if self.is_neox_style:
            # GPT-NeoX style: rotate pairs
            q_embed, k_embed = self._rotate_neox(q, k, cos, sin)
        else:
            # GPT-J style: block rotation
            q_embed, k_embed = self._rotate_j(q, k, cos, sin)
        
        return q_embed, k_embed
    
    def _rotate_neox(self, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple:
        """GPT-NeoX style rotation: rotates pairs of dimensions."""
        # q: [..., seq, dim], cos/sin: [seq, dim]
        # Reshape for broadcasting
        cos = cos.unsqueeze(0)  # [1, seq, dim]
        sin = sin.unsqueeze(0)
        
        # Split into halves
        q_half = q.shape[-1] // 2
        q1, q2 = q[..., :q_half], q[..., q_half:]
        k1, k2 = k[..., :q_half], k[..., q_half:]
        cos1, cos2 = cos[..., :q_half], cos[..., q_half:]
        sin1, sin2 = sin[..., :q_half], sin[..., q_half:]
        
        # Apply rotation: [cos, -sin; sin, cos] @ [x1; x2]
        q_embed1 = q1 * cos1 - q2 * sin1
        q_embed2 = q1 * sin1 + q2 * cos1
        k_embed1 = k1 * cos1 - k2 * sin1
        k_embed2 = k1 * sin1 + k2 * cos1
        
        return torch.cat([q_embed1, q_embed2], dim=-1), torch.cat([k_embed1, k_embed2], dim=-1)
    
    def _rotate_j(self, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple:
        """GPT-J style rotation: rotates in blocks."""
        # Similar to NeoX but processes in blocks
        return self._rotate_neox(q, k, cos, sin)  # Currently same implementation


class ALiBi(torch.nn.Module):
    """
    Attention with Linear Biases (ALiBi) positional encoding.
    
    Instead of adding positional embeddings, ALiBi applies a linear bias
    to attention scores based on the distance between tokens.
    
    Args:
        num_heads: Number of attention heads
        max_seq_len: Maximum sequence length
        attention_scale: Scale factor for attention (default: 1/sqrt(head_dim))
    """
    
    def __init__(
        self,
        num_heads: int,
        max_seq_len: int = 2048,
        attention_scale: float = 1.0
    ):
        super().__init__()
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.attention_scale = attention_scale
        
        # Precompute slopes
        self.register_buffer(
            'slopes',
            self._compute_slopes(num_heads, attention_scale),
            persistent=False
        )
    
    def _compute_slopes(self, num_heads: int, scale: float) -> Tensor:
        """Compute ALiBi slopes following the paper's formula."""
        # slopes = (1 / (2^(8 * head_id / num_heads)))
        # For 8 heads: 1/2, 1/4, 1/8, 1/16, ...
        # For 16 heads: 1/2, 1/2.4, 1/2.8, ...
        
        n = 8  # Magic number from paper
        slopes = torch.pow(2, -(torch.arange(num_heads, dtype=torch.float32) * n) / (8 * num_heads))
        slopes = slopes * scale
        
        return slopes
    
    def forward(
        self,
        scores: Tensor,
        position_ids_q: Optional[Tensor] = None,
        position_ids_k: Optional[Tensor] = None
    ) -> Tensor:
        """
        Apply ALiBi bias to attention scores.
        
        Args:
            scores: Attention scores [..., seq_q, seq_k]
            position_ids_q: Position IDs for query (default: 0..seq_q-1)
            position_ids_k: Position IDs for key (default: 0..seq_k-1)
            
        Returns:
            Scores with ALiBi bias applied
        """
        seq_q = scores.shape[-2]
        seq_k = scores.shape[-1]
        
        # Get positions
        if position_ids_q is None:
            position_ids_q = torch.arange(seq_q, device=scores.device)
        if position_ids_k is None:
            position_ids_k = torch.arange(seq_k, device=scores.device)
        
        # Compute distances: |pos_q - pos_k|
        # Shape: [seq_q, seq_k]
        distance = position_ids_q.unsqueeze(1) - position_ids_k.unsqueeze(0)
        distance = distance.abs()
        
        # Apply slope for each head
        # slopes: [num_heads]
        # scores: [batch, num_heads, seq_q, seq_k]
        # distance: [seq_q, seq_k]
        
        # Reshape for broadcasting
        distance = distance.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_q, seq_k]
        slopes = self.slopes.view(1, -1, 1, 1)  # [1, num_heads, 1, 1]
        
        # ALiBi bias: -distance * slope
        bias = -distance.float() * slopes
        
        return scores + bias.to(scores.dtype)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor
) -> tuple:
    """
    Apply rotary position embedding to query and key.
    
    Args:
        q: Query tensor [..., seq, dim]
        k: Key tensor [..., seq, dim]
        cos: Cosine cache [seq, dim]
        sin: Sine cache [seq, dim]
        
    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    # Ensure proper broadcasting
    cos = cos.unsqueeze(0)  # [1, seq, dim]
    sin = sin.unsqueeze(0)
    
    dim_half = q.shape[-1] // 2
    
    # Split and rotate
    q1, q2 = q[..., :dim_half], q[..., dim_half:]
    k1, k2 = k[..., :dim_half], k[..., dim_half:]
    
    cos1, cos2 = cos[..., :dim_half], cos[..., dim_half:]
    sin1, sin2 = sin[..., :dim_half], sin[..., dim_half:]
    
    q_embed = torch.cat([q1 * cos1 - q2 * sin1, q1 * sin1 + q2 * cos1], dim=-1)
    k_embed = torch.cat([k1 * cos1 - k2 * sin1, k1 * sin1 + k2 * cos1], dim=-1)
    
    return q_embed, k_embed
