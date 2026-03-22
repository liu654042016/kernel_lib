import torch
from torch import Tensor
from typing import Optional


class SiLU(torch.nn.Module):
    """
    Sigmoid Linear Unit (SiLU) / Swish activation.
    
    Computes: x * sigmoid(x)
    
    Equivalent to: torch.nn.SiLU() or torch.nn.functional.silu()
    Included for completeness and potential CUDA optimization.
    """
    
    def __init__(self, inplace: bool = False):
        super().__init__()
        self.inplace = inplace
    
    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.silu(x, inplace=self.inplace)


class GELU(torch.nn.Module):
    """
    Gaussian Error Linear Unit (GELU) activation.
    
    Computes: x * Phi(x) where Phi is the CDF of the standard normal distribution.
    
    Args:
        approximate: 'none' for exact, 'tanh' for tanh approximation (faster)
    """
    
    def __init__(self, approximate: str = 'tanh'):
        super().__init__()
        self.approximate = approximate
    
    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.gelu(x, approximate=self.approximate)


class SwiGLU(torch.nn.Module):
    """
    SwiGLU activation function for modern LLMs (LLaMA, etc.).
    
    Computes: SiLU(W1 @ x) * (W2 @ x)
    
    This is typically fused with the preceding linear layer for efficiency.
    
    Args:
        w1: First linear layer
        w2: Second linear layer
        inplace: Whether to use in-place operations
    """
    
    def __init__(self, w1: Tensor, w2: Optional[Tensor] = None, inplace: bool = False):
        super().__init__()
        self.w1 = w1
        self.w2 = w2
        self.inplace = inplace
    
    def forward(self, x: Tensor) -> Tensor:
        return swiglu(x, self.w1, self.w2, inplace=self.inplace)
    
    @classmethod
    def from_linear(cls, linear: torch.nn.Linear, w2: Optional[Tensor] = None, **kwargs):
        return cls(linear.weight, w2, **kwargs)


class FusedMLP(torch.nn.Module):
    """
    Fused MLP block commonly used in LLMs.
    
    Implements: MLP = GELU(W1 @ x) * (W3 @ x) + W2 @ x + residual
    
    Or for SwiGLU: MLP = SiLU(W1 @ x) * (W2 @ x) + residual
    
    Args:
        hidden_size: Input/output dimension
        intermediate_size: Size of intermediate layer (typically 4 * hidden_size)
        activation: 'silu' or 'gelu'
        bias: Include bias in linear layers
    """
    
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = 'silu',
        bias: bool = True,
        device=None,
        dtype=torch.float16
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.activation = activation
        
        # Gate and up projections
        self.w1 = torch.nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.w2 = torch.nn.Linear(intermediate_size, hidden_size, bias=bias)
        
        # Optional down projection / residual transform (used in some models)
        self.w3 = torch.nn.Linear(hidden_size, intermediate_size, bias=bias) if activation == 'gelu' else None
        
        # Activation function
        if activation == 'silu':
            self.act_fn = torch.nn.SiLU(inplace=True)
        elif activation == 'gelu':
            self.act_fn = torch.nn.GELU(approximate='tanh')
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x: Tensor, residual: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: [batch, seq, hidden_size]
            residual: Optional residual connection
            
        Returns:
            Tuple of (output, new_residual)
        """
        # Gate projection
        gate = self.act_fn(self.w1(x))
        
        # Up projection
        up = self.w2.weight @ x.transpose(-2, -1)
        up = up.transpose(-2, -1)
        if self.w2.bias is not None:
            up = up + self.w2.bias
        
        # Fused gate * up
        if self.w3 is not None:
            # GELU version: GELU(W3 @ x) * up
            down = self.act_fn(self.w3(x)) * up
        else:
            # SiLU version: SiLU(gate) * up
            down = gate * up
        
        # Residual connection
        if residual is not None:
            down = down + residual
        
        return down


def silu(x: Tensor, inplace: bool = False) -> Tensor:
    """
    Sigmoid Linear Unit (SiLU) / Swish activation.
    
    Args:
        x: Input tensor
        inplace: Use in-place operations
        
    Returns:
        Activated tensor
    """
    return torch.nn.functional.silu(x, inplace=inplace)


def gelu(x: Tensor, approximate: str = 'tanh') -> Tensor:
    """
    Gaussian Error Linear Unit (GELU) activation.
    
    Args:
        x: Input tensor
        approximate: 'none' for exact, 'tanh' for tanh approximation
        
    Returns:
        Activated tensor
    """
    return torch.nn.functional.gelu(x, approximate=approximate)


def swiglu(
    x: Tensor,
    w1: Tensor,
    w2: Optional[Tensor] = None,
    b1: Optional[Tensor] = None,
    b2: Optional[Tensor] = None,
    inplace: bool = False
) -> Tensor:
    """
    SwiGLU activation function.
    
    Computes: SiLU(W1 @ x) * (W2 @ x)
    
    Args:
        x: Input tensor [..., hidden_size]
        w1: First projection matrix [intermediate_size, hidden_size]
        w2: Second projection matrix [intermediate_size, hidden_size]
        b1: Optional bias for first projection
        b2: Optional bias for second projection
        inplace: Use in-place operations
        
    Returns:
        Output tensor [..., intermediate_size]
    """
    # First projection and activation
    gate = torch.nn.functional.linear(x, w1, b1)
    gate = silu(gate, inplace)
    
    # Second projection (if separate)
    if w2 is not None:
        up = torch.nn.functional.linear(x, w2, b2)
    else:
        # In-place version: use gate as both inputs
        up = gate.clone()
    
    # Element-wise multiply
    if inplace:
        return gate.mul_(up)
    else:
        return gate * up


def fused_dense_gelu_dense(
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    bias1: Optional[Tensor] = None,
    bias2: Optional[Tensor] = None,
) -> Tensor:
    """
    Fused dense + GELU + dense operation.
    
    Computes: W2 @ (GELU(W1 @ x + b1)) + b2
    
    Args:
        x: Input tensor [..., hidden_size]
        w1: First weight matrix [intermediate_size, hidden_size]
        w2: Second weight matrix [hidden_size, intermediate_size]
        bias1: Optional bias for first linear
        bias2: Optional bias for second linear
        
    Returns:
        Output tensor [..., hidden_size]
    """
    # First linear + GELU
    hidden = torch.nn.functional.linear(x, w1, bias1)
    hidden = gelu(hidden)
    
    # Second linear
    output = torch.nn.functional.linear(hidden, w2, bias2)
    
    return output
