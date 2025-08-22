import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora import LoraLayer
from peft.utils import PeftType
from typing import Optional, List, Union
import math

class RavanConfig(LoraConfig):
    """
    Configuration class for RAVAN (Rank-Adaptive Variable-head Attention Networks).
    Extends LoraConfig to support multi-head architecture with trainable scaling factors.
    """
    
    def __init__(
        self,
        r: int = 8,
        lora_alpha: float = 32,
        lora_dropout: float = 0.1,
        target_modules: Optional[Union[List[str], str]] = None,
        num_heads: int = 4,
        b_var: float = 0.0,
        r_var: float = 0.02,
        a_var: float = 0.02,
        init_scheme: str = "random_normal",
        **kwargs
    ):
        # Initialize parent LoraConfig
        super().__init__(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            **kwargs
        )
        
        # RAVAN-specific parameters
        self.num_heads = num_heads
        self.b_var = b_var
        self.r_var = r_var
        self.a_var = a_var
        self.init_scheme = init_scheme
        self.peft_type = PeftType.LORA  # Still use LORA type for compatibility

class RavanLayer(nn.Module):
    """
    RAVAN layer implementation with multi-head architecture.
    Each head has its own A, R, B matrices and scaling factor.
    """
    
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 8,
        lora_alpha: float = 32,
        lora_dropout: float = 0.1,
        num_heads: int = 4,
        b_var: float = 0.0,
        r_var: float = 0.02,
        a_var: float = 0.02,
        init_scheme: str = "random_normal",
        **kwargs
    ):
        super().__init__()
        
        self.base_layer = base_layer
        self.adapter_name = adapter_name
        self.r = r
        self.lora_alpha = lora_alpha
        self.num_heads = num_heads
        self.b_var = b_var
        self.r_var = r_var
        self.a_var = a_var
        self.init_scheme = init_scheme
        
        # Get dimensions from base layer
        if hasattr(base_layer, 'weight'):
            out_features, in_features = base_layer.weight.shape
        else:
            raise ValueError("Base layer must have weight attribute")
        
        # Create RAVAN parameters for each head
        self.ravan_A = nn.ParameterDict()
        self.ravan_H = nn.ParameterDict()
        self.ravan_B = nn.ParameterDict()
        self.ravan_scaling = nn.ParameterDict()
        
        for i in range(num_heads):
            head_name = f"head_{i}"
            
            # Initialize A, R, B matrices for each head
            self.ravan_A[head_name] = nn.Parameter(
                torch.randn(r, in_features) * a_var
            )
            self.ravan_H[head_name] = nn.Parameter(
                torch.randn(r, r) * r_var
            )
            self.ravan_B[head_name] = nn.Parameter(
                torch.randn(out_features, r) * b_var
            )
            # Trainable scaling factor for each head
            self.ravan_scaling[head_name] = nn.Parameter(
                torch.tensor(1.0)
            )
        
        # Apply custom initialization if specified
        if init_scheme != "random_normal":
            self._apply_init_scheme(in_features, out_features)
        
        # Dropout layer
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()
        
        # Freeze base layer
        for param in self.base_layer.parameters():
            param.requires_grad = False
    
    def _apply_init_scheme(self, in_features, out_features):
        """Apply custom initialization schemes."""
        if self.init_scheme == "gram_schmidt":
            self._gram_schmidt_init(in_features, out_features)
        elif self.init_scheme == "constant":
            self._constant_init(in_features, out_features)
        elif self.init_scheme == "shared_subspace":
            self._shared_subspace_init(in_features, out_features)
    
    def _gram_schmidt_init(self, in_features, out_features):
        """Initialize using Gram-Schmidt orthogonalization."""
        # Create orthonormal B matrices
        B_all = torch.randn(out_features, self.r * self.num_heads)
        q, _ = torch.linalg.qr(B_all, mode="reduced")
        
        # Create orthonormal A matrices  
        A_all = torch.randn(self.r * self.num_heads, in_features)
        q_a, _ = torch.linalg.qr(A_all.t(), mode="reduced")
        A_all = q_a.t()
        
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            self.ravan_B[head_name].data = q[:, i * self.r : (i + 1) * self.r].clone()
            self.ravan_A[head_name].data = A_all[i * self.r : (i + 1) * self.r, :].clone()
    
    def _constant_init(self, in_features, out_features):
        """Initialize all heads with the same values."""
        B_shared = torch.randn(out_features, self.r) * self.b_var
        A_shared = torch.randn(self.r, in_features) * self.a_var
        
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            self.ravan_B[head_name].data = B_shared.clone()
            self.ravan_A[head_name].data = A_shared.clone()
    
    def _shared_subspace_init(self, in_features, out_features):
        """Initialize heads in a shared subspace."""
        M = torch.randn(out_features, self.r)
        N = torch.randn(self.r, in_features)
        
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            R_i = torch.eye(self.r) + 0.01 * torch.randn(self.r, self.r)
            self.ravan_B[head_name].data = (M @ R_i * self.b_var).clone()
            self.ravan_A[head_name].data = (R_i @ N * self.a_var).clone()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RAVAN layer."""
        device = x.device
        # Base layer computation
        if hasattr(self.base_layer, 'bias') and self.base_layer.bias is not None:
            result = F.linear(x, self.base_layer.weight, self.base_layer.bias)
        else:
            result = F.linear(x, self.base_layer.weight)
        
        # Multi-head RAVAN computation
        ravan_output = torch.zeros_like(result)
        
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            A_i = self.ravan_A[head_name].to(device)  # Ensure on correct device
            R_i = self.ravan_H[head_name].to(device)  # Ensure on correct device
            B_i = self.ravan_B[head_name].to(device)  # Ensure on correct device
            scaling_i = self.ravan_scaling[head_name].to(device)  # Ensure on correct device
            
            # Compute B_i @ R_i @ A_i @ x with scaling
            update = F.linear(x, A_i)  # A_i @ x
            update = F.linear(update, R_i)  # R_i @ (A_i @ x)  
            update = F.linear(update, B_i)  # B_i @ (R_i @ A_i @ x)
            update = scaling_i * update  # Apply trainable scaling
            
            ravan_output = ravan_output + update
        
        # Apply dropout and combine with base output
        ravan_output = self.lora_dropout(ravan_output)
        
        return result + ravan_output

def get_ravan_model(model, config: RavanConfig):
    """
    Convert a model to use RAVAN layers.
    This replaces target modules with RAVAN layers.
    """
    from peft.utils import _get_submodules
    
    key_list = [key for key, _ in model.named_modules()]
    
    for key in key_list:
        if any(target_key in key for target_key in config.target_modules):
            parent, target, target_name = _get_submodules(model, key)
            
            if isinstance(target, nn.Linear):
                # Create RAVAN layer
                ravan_layer = RavanLayer(
                    base_layer=target,
                    adapter_name="default",
                    r=config.r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    num_heads=config.num_heads,
                    b_var=config.b_var,
                    r_var=config.r_var,
                    a_var=config.a_var,
                    init_scheme=config.init_scheme
                )
                
                # Replace the module
                setattr(parent, target_name, ravan_layer)
    
    return model