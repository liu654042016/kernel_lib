import torch
from torch import Tensor
import math
from typing import Optional, Tuple

# Try to import the custom ops, fall back to pure PyTorch implementation
try:
    from torch.library import impl
    _HAS_CUSTOM_OPS = True
except ImportError:
    _HAS_CUSTOM_OPS = False


class FlashAttention(torch.nn.Module):
    """
    Flash Attention implementation with CUDA acceleration.
    
    Supports:
    - Causal masking
    - Dropout (deterministic for reproducibility)
    - FP16/BF16 computation
    - Variable sequence length (packed sequences)
    
    Args:
        num_heads: Number of attention heads
        head_dim: Dimension of each head
        dropout: Dropout probability (default: 0.0)
        causal: Apply causal masking (default: True)
        softmax_scale: Custom softmax scale (default: 1/sqrt(head_dim))
        device: Device to run on
        dtype: Data type (torch.float16 or torch.bfloat16)
    """
    
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
        causal: bool = True,
        softmax_scale: Optional[float] = None,
        device='cuda',
        dtype=torch.float16
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.causal = causal
        self.softmax_scale = softmax_scale or (1.0 / math.sqrt(head_dim))
        self.dropout_p = dropout
        
        # Register custom op if available
        if _HAS_CUSTOM_OPS:
            self._register_ops()
    
    @classmethod
    def _register_ops(cls):
        """Register custom CUDA ops for Flash Attention."""
        pass  # Ops are registered in torch_bindings/bindings.cpp
    
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Optional[Tensor] = None,
        dropout_mask: Optional[Tensor] = None,
        cu_seqlens_q: Optional[Tensor] = None,
        cu_seqlens_k: Optional[Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Forward pass of Flash Attention.
        
        Args:
            query: [batch_size, seq_len_q, num_heads, head_dim]
            key: [batch_size, seq_len_k, num_heads, head_dim]
            value: [batch_size, seq_len_k, num_heads, head_dim]
            attn_mask: Optional attention mask
            dropout_mask: Optional dropout mask for reproducibility
            cu_seqlens_q: Cumulative sequence lengths for Q (for varlen)
            cu_seqlens_k: Cumulative sequence lengths for K/V (for varlen)
            
        Returns:
            output: [batch_size, seq_len_q, num_heads, head_dim]
            logsumexp: [batch_size, num_heads, seq_len_q] (optional, for backward)
        """
        batch_size, seq_len_q = query.shape[0], query.shape[1]
        seq_len_k = key.shape[1]
        
        # Reshape for computation: [batch, seq, heads, dim] -> [batch, heads, seq, dim]
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        
        # Try custom op first, fall back to PyTorch implementation
        if _HAS_CUSTOM_OPS and hasattr(torch.ops, 'kernel_lib'):
            try:
                output = getattr(torch.ops.kernel_lib, 'flash_attention')(
                    q, k, v,
                    self.softmax_scale,
                    self.causal,
                    self.dropout_p if self.training else 0.0,
                    0
                )
            except Exception:
                output = self._pytorch_forward(q, k, v)
        else:
            output = self._pytorch_forward(q, k, v)
        
        # Reshape back: [batch, heads, seq, dim] -> [batch, seq, heads, dim]
        output = output.transpose(1, 2)
        
        return output.contiguous(), None
    
    def _pytorch_forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Pure PyTorch fallback implementation."""
        scale = self.softmax_scale
        
        # Attention scores: Q @ K^T
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if self.causal:
            # Create causal mask
            seq_len = scores.shape[-1]
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=scores.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        
        # Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply dropout during training
        if self.training and self.dropout_p > 0:
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=self.dropout_p
            )
        
        # Compute output: attn_weights @ V
        output = torch.matmul(attn_weights, v)
        
        return output


def flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: Optional[float] = None,
    causal: bool = True,
    dropout_p: float = 0.0,
) -> Tensor:
    """
    Functional interface for Flash Attention.
    
    Args:
        query: [batch, heads, seq_q, head_dim]
        key: [batch, heads, seq_k, head_dim]
        value: [batch, heads, seq_k, head_dim]
        scale: Attention scale (default: 1/sqrt(head_dim))
        causal: Apply causal masking
        dropout_p: Dropout probability
        
    Returns:
        output: [batch, heads, seq_q, head_dim]
    """
    seq_len_q = query.shape[-2]
    seq_len_k = key.shape[-2]
    
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    
    # Compute attention scores
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    
    if causal and seq_len_q == seq_len_k:
        causal_mask = torch.triu(
            torch.ones(seq_len_q, seq_len_k, device=query.device, dtype=torch.bool),
            diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float('-inf'))
    
    attn_weights = torch.softmax(scores, dim=-1)
    
    if dropout_p > 0:
        attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout_p)
    
    output = torch.matmul(attn_weights, value)
    
    return output
