import torch
from torch import Tensor
from typing import Optional
import math


class RMSNorm(torch.nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).
    
    Unlike LayerNorm, RMSNorm only normalizes by the root mean square of the sum,
    which is more efficient and performs similarly in practice.
    
    Args:
        normalized_shape: Shape of the input to normalize
        eps: Epsilon for numerical stability (default: 1e-5)
        elementwise_affine: Whether to apply learnable affine transformation (default: True)
        device: Device to run on
        dtype: Data type
    """
    
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        device=None,
        dtype=torch.float16
    ):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        
        if elementwise_affine:
            self.weight = torch.nn.Parameter(
                torch.ones(normalized_shape, device=device, dtype=dtype)
            )
        else:
            self.register_parameter('weight', None)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [..., normalized_shape]
            
        Returns:
            Normalized tensor with same shape as input
        """
        # Compute RMS: sqrt(mean(x^2))
        rms = torch.rsqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        
        # Normalize
        output = x.float() * rms
        
        # Apply weight if affine transform is enabled
        if self.elementwise_affine:
            output = output * self.weight.float()
        
        return output.to(x.dtype)


class LayerNorm(torch.nn.Module):
    """
    Layer Normalization with optional residual connection support.
    
    Args:
        normalized_shape: Shape of the input to normalize
        eps: Epsilon for numerical stability (default: 1e-5)
        bias: Include bias term (default: True)
        device: Device to run on
        dtype: Data type
    """
    
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        bias: bool = True,
        device=None,
        dtype=torch.float16
    ):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        
        self.weight = torch.nn.Parameter(
            torch.ones(normalized_shape, device=device, dtype=dtype)
        )
        self.bias = torch.nn.Parameter(
            torch.zeros(normalized_shape, device=device, dtype=dtype)
        ) if bias else None
    
    def forward(self, x: Tensor, residual: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: [..., normalized_shape]
            residual: Optional residual to add before normalization
            
        Returns:
            Normalized tensor
        """
        # Add residual if provided
        if residual is not None:
            x = x.float() + residual.float()
        
        # Compute mean and variance
        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        output = (x - mean) * torch.rsqrt(var + self.eps)
        
        # Apply affine transform
        output = output * self.weight.float() + (
            self.bias.float() if self.bias is not None else 0
        )
        
        return output.to(x.dtype)


class FusedLayerNormResidual(torch.nn.Module):
    """
    Fused LayerNorm with residual addition for transformer blocks.
    
    Computes: LayerNorm(x + residual) efficiently in a single kernel.
    
    Args:
        hidden_size: Size of the hidden dimension
        eps: Epsilon for numerical stability
        bias: Include bias in LayerNorm
    """
    
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        bias: bool = True,
        device=None,
        dtype=torch.float16
    ):
        super().__init__()
        self.layernorm = LayerNorm(hidden_size, eps, bias, device, dtype)
    
    def forward(
        self,
        x: Tensor,
        residual: Tensor,
        residual_scale: float = 1.0
    ) -> Tensor:
        """
        Args:
            x: [..., hidden_size] - Main input
            residual: [..., hidden_size] - Residual input
            residual_scale: Scale factor for residual
            
        Returns:
            Tuple of (output, new_residual) if return_residual else just output
        """
        # Fused residual add: x = x + residual * scale
        combined = x.float() + residual.float() * residual_scale
        
        # Apply LayerNorm
        output = self.layernorm(combined)
        
        return output


def rms_norm(
    x: Tensor,
    weight: Optional[Tensor] = None,
    eps: float = 1e-5
) -> Tensor:
    """
    Functional interface for RMSNorm.
    
    Args:
        x: Input tensor [..., hidden_size]
        weight: Optional weight tensor [hidden_size]
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized tensor
    """
    rms = torch.rsqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    output = x.float() * rms
    
    if weight is not None:
        output = output * weight.float()
    
    return output.to(x.dtype)


def layer_norm(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5
) -> Tensor:
    """
    Functional interface for LayerNorm.
    
    Args:
        x: Input tensor [..., hidden_size]
        weight: Weight tensor [hidden_size]
        bias: Optional bias tensor [hidden_size]
        eps: Epsilon for numerical stability
        
    Returns:
        Normalized tensor
    """
    mean = torch.mean(x.float(), dim=-1, keepdim=True)
    var = torch.var(x.float(), dim=-1, keepdim=True, unbiased=False)
    
    output = (x.float() - mean) * torch.rsqrt(var + eps)
    output = output * weight.float()
    
    if bias is not None:
        output = output + bias.float()
    
    return output.to(x.dtype)
