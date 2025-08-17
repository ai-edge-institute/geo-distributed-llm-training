"""
Fixed RAVAN Integration for GPT2ForQuestionAnswering
This module fixes the target module detection and handles both text generation and QA tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
from typing import Optional, List, Union, Dict, Any

class RavanLayer(nn.Module):
    """
    RAVAN layer implementation with multi-head architecture.
    Each head has its own A, R, B matrices and scaling factor.
    """
    
    def __init__(
        self,
        base_layer: nn.Module,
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
        self.r = r
        self.lora_alpha = lora_alpha
        self.num_heads = num_heads
        self.b_var = b_var
        self.r_var = r_var
        self.a_var = a_var
        self.init_scheme = init_scheme
        
        # Get dimensions from base layer
        if hasattr(base_layer, 'weight'):
            if isinstance(base_layer, nn.Linear):
                out_features, in_features = base_layer.weight.shape
                print(f"Linear: weight.shape={base_layer.weight.shape}, using {in_features} -> {out_features}")
            elif 'Conv1D' in str(type(base_layer)):
                # Conv1D: weight.shape is (out_features, in_features) - same as Linear
                in_features, out_features = base_layer.weight.shape  # Keep your original "SWAPPED" logic!
                #print(f"Conv1D INIT: weight.shape={base_layer.weight.shape}, using {in_features} -> {out_features}")

            else:
                out_features, in_features = base_layer.weight.shape
                print(f"Other: weight.shape={base_layer.weight.shape}, using {in_features} -> {out_features}")
        else:
            raise ValueError("Base layer must have weight attribute")
        
        # Create RAVAN parameters for each head
        self.ravan_A = nn.ParameterDict()
        self.ravan_H = nn.ParameterDict()  # Changed from ravan_R to ravan_H
        self.ravan_B = nn.ParameterDict()
        self.ravan_scaling = nn.ParameterDict()
        
        for i in range(num_heads):
            head_name = f"head_{i}"
            
            self.ravan_A[head_name] = nn.Parameter(
                torch.randn(r, in_features) * a_var,
                requires_grad=False  # A is frozen
            )
            self.ravan_H[head_name] = nn.Parameter(  # Changed from ravan_R
                torch.randn(r, r) * r_var,
                requires_grad=True   # H is trainable
            )
            self.ravan_B[head_name] = nn.Parameter(
                torch.randn(out_features, r) * b_var,
                requires_grad=False  # B is frozen
            )
            self.ravan_scaling[head_name] = nn.Parameter(
                torch.tensor(1.0),
                requires_grad=True   # Scaling is trainable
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

        self.active_heads = list(range(num_heads))  # All heads active by default
        self.frozen_heads = []  # Track which heads are frozen
    
    def freeze_heads_by_indices(self, head_indices_to_freeze: List[int]):
        """Freeze specific heads by their indices."""
        for head_idx in head_indices_to_freeze:
            if head_idx < self.num_heads and head_idx not in self.frozen_heads:
                head_name = f"head_{head_idx}"
                
                # Freeze the trainable parameters for this head
                if head_name in self.ravan_H:
                    self.ravan_H[head_name].requires_grad = False
                if head_name in self.ravan_scaling:
                    self.ravan_scaling[head_name].requires_grad = False
                
                self.frozen_heads.append(head_idx)
                print(f"  Froze head {head_idx}")
        
        # Update active heads list
        self.active_heads = [i for i in range(self.num_heads) if i not in self.frozen_heads]
        print(f"Active heads: {self.active_heads}")
    
    def freeze_heads_by_fraction(self, keep_fraction: float, ranking_method: str = "random"):
        """
        Freeze heads to keep only a fraction of them active.
        
        Args:
            keep_fraction: Fraction of heads to keep active (0.0 to 1.0)
            ranking_method: "random", "weight", or "gradient"
        """
        num_heads_to_keep = max(1, int(keep_fraction * self.num_heads))
        num_heads_to_freeze = self.num_heads - num_heads_to_keep
        
        if num_heads_to_freeze <= 0:
            return  # Nothing to freeze
        
        if ranking_method == "random":
            # Random head selection
            import random
            heads_to_freeze = random.sample(range(self.num_heads), num_heads_to_freeze)
        
        elif ranking_method == "weight":
            # Freeze heads with smallest weight norms
            head_norms = []
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                h_norm = torch.norm(self.ravan_H[head_name], p='fro').item()
                scaling = self.ravan_scaling[head_name].item()
                weighted_norm = scaling * h_norm
                head_norms.append((i, weighted_norm))
            
            # Sort by norm (ascending) and take the smallest
            head_norms.sort(key=lambda x: x[1])
            heads_to_freeze = [head_idx for head_idx, _ in head_norms[:num_heads_to_freeze]]
        
        else:  # gradient-based would require more complex implementation
            heads_to_freeze = list(range(num_heads_to_freeze))  # Fallback
        
        self.freeze_heads_by_indices(heads_to_freeze)
    
    def unfreeze_all_heads(self):
        """Unfreeze all heads (restore to full RAVAN)."""
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            if head_name in self.ravan_H:
                self.ravan_H[head_name].requires_grad = True
            if head_name in self.ravan_scaling:
                self.ravan_scaling[head_name].requires_grad = True
        
        self.frozen_heads = []
        self.active_heads = list(range(self.num_heads))
        print(f"All {self.num_heads} heads unfrozen")
    
    def _apply_init_scheme(self, in_features, out_features):
        """Apply custom initialization schemes."""
        if self.init_scheme == "gram_schmidt":
            self._gram_schmidt_init(in_features, out_features)
        elif self.init_scheme == "constant":
            self._constant_init(in_features, out_features)
        elif self.init_scheme == "shared_subspace":
            self._shared_subspace_init(in_features, out_features)
    
    def _gram_schmidt_init(self, in_features, out_features):
        """Initialize using Gram-Schmidt orthogonalization to ensure orthogonal subspaces."""
    
        # Step 1: Create orthonormal B matrices (column orthogonalization)
        B_all = torch.randn(out_features, self.r * self.num_heads)
        # QR decomposition gives us orthonormal columns
        q_b, _ = torch.linalg.qr(B_all, mode="reduced")
        
        # Step 2: Create orthonormal A matrices (row orthogonalization)  
        A_all = torch.randn(self.r * self.num_heads, in_features)
        # For row orthogonalization, we orthogonalize columns of transpose
        q_a, _ = torch.linalg.qr(A_all.t(), mode="reduced")
        A_all_ortho = q_a.t().contiguous()  # Transpose back to get orthonormal rows
        
        # Step 3: Assign orthogonal blocks to each head
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                start_idx = i * self.r
                end_idx = (i + 1) * self.r
                
                # Assign orthogonal column blocks to B_i
                self.ravan_B[head_name].data.copy_(
                    q_b[:, start_idx:end_idx]
                )
                
                # Assign orthogonal row blocks to A_i  
                self.ravan_A[head_name].data.copy_(
                    A_all_ortho[start_idx:end_idx, :]
                )
                
                # H matrices get identity + small noise initialization
                self.ravan_H[head_name].data.copy_(  # Changed from ravan_R to ravan_H
                    torch.eye(self.r) + 0.01 * torch.randn(self.r, self.r)
                )
        
        print(f"✅ Gram-Schmidt initialization: {self.num_heads} heads with orthogonal subspaces")
    
    def _constant_init(self, in_features, out_features):
        """Initialize all heads with the same values."""
        B_shared = torch.randn(out_features, self.r) * self.b_var
        A_shared = torch.randn(self.r, in_features) * self.a_var
        H_shared = torch.randn(self.r, self.r) * self.r_var  # Add H initialization
        
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                self.ravan_B[head_name].data.copy_(B_shared)
                self.ravan_A[head_name].data.copy_(A_shared)
                self.ravan_H[head_name].data.copy_(H_shared)  # Changed from ravan_R

    def _shared_subspace_init(self, in_features, out_features):
        """Initialize heads in a shared subspace."""
        M = torch.randn(out_features, self.r)
        N = torch.randn(self.r, in_features)
        
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                H_i = torch.eye(self.r) + 0.01 * torch.randn(self.r, self.r)
                
                self.ravan_B[head_name].data.copy_(
                    (M @ H_i * self.b_var)
                )
                self.ravan_A[head_name].data.copy_(
                    (H_i @ N * self.a_var)
                )
                # H gets the transformation matrix
                self.ravan_H[head_name].data.copy_(H_i * self.r_var)  # Changed from ravan_R
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RAVAN layer."""
        # Get the device from input tensor
        device = x.device

        # DEBUG: Print which layer this is
        layer_info = "unknown"
        if hasattr(self.base_layer, 'weight'):
            layer_info = f"weight_shape={self.base_layer.weight.shape}"
        #print(f"🔍 RAVAN Forward in layer with {layer_info}")
        
        # Base layer computation - handle both Linear and Conv1D
        if isinstance(self.base_layer, nn.Linear):
            # Standard Linear layer
            if hasattr(self.base_layer, 'bias') and self.base_layer.bias is not None:
                result = F.linear(x, self.base_layer.weight, self.base_layer.bias)
            else:
                result = F.linear(x, self.base_layer.weight)
        elif 'Conv1D' in str(type(self.base_layer)):
            # Conv1D layer from transformers - call the layer directly
            result = self.base_layer(x)
        else:
            # Fallback to F.linear for other types
            if hasattr(self.base_layer, 'bias') and self.base_layer.bias is not None:
                result = F.linear(x, self.base_layer.weight, self.base_layer.bias)
            else:
                result = F.linear(x, self.base_layer.weight)
        
        # Multi-head RAVAN computation
        ravan_output = torch.zeros_like(result)
        
        for i in range(self.num_heads):
            head_name = f"head_{i}"
            A_i = self.ravan_A[head_name]
            H_i = self.ravan_H[head_name]
            B_i = self.ravan_B[head_name]
            scaling_i = self.ravan_scaling[head_name]
            
            # Ensure all tensors are on the same device as input
            if A_i.device != device:
                A_i = A_i.to(device)
            if H_i.device != device:
                H_i = H_i.to(device)
            if B_i.device != device:
                B_i = B_i.to(device)
            if scaling_i.device != device:
                scaling_i = scaling_i.to(device)

            #print(f"Layer {layer_info} Head {i}: x.shape={x.shape}, A_i.shape={A_i.shape}, H_i.shape={H_i.shape}, B_i.shape={B_i.shape}")
        
            # This line is failing:
            # update = F.linear(x, A_i)
            # break  # Stop after first head to see the error clearly


            #print(f"Head {i}: x.shape={x.shape}, A_i.shape={A_i.shape}, H_i.shape={H_i.shape}, B_i.shape={B_i.shape}")
        
            # Try the computation step by step
            update = F.linear(x, A_i)
            #print(f"After A_i: update.shape={update.shape}")
            
            update = F.linear(update, H_i)
            #print(f"After H_i.T: update.shape={update.shape}")
            
            # This line is probably failing:
            update = F.linear(update, B_i)
            #print(f"After B_i.T: update.shape={update.shape}")
            
            # Compute B_i @ H_i @ A_i @ x with scaling
            # update = F.linear(x, A_i)           # A_i @ x -> shape: (..., r)
            # update = F.linear(update, H_i.T)    # H_i^T @ (A_i @ x) -> shape: (..., r)
            # update = F.linear(update, B_i.T)    # B_i^T @ (H_i^T @ A_i @ x) -> shape: (..., out_features)
            update = scaling_i * update    
            
            ravan_output = ravan_output + update
        
        # Apply dropout and combine with base output
        ravan_output = self.lora_dropout(ravan_output)
        
        return result + ravan_output


class RavanConfig:
    """Configuration class for RAVAN."""
    
    def __init__(
        self,
        r: int = 8,
        lora_alpha: float = 32,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        num_heads: int = 4,
        b_var: float = 0.0,
        r_var: float = 0.02,
        a_var: float = 0.02,
        init_scheme: str = "random_normal",
        **kwargs
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or []
        self.num_heads = num_heads
        self.b_var = b_var
        self.r_var = r_var
        self.a_var = a_var
        self.init_scheme = init_scheme


def get_gpt2_target_modules(model):
    """
    Automatically detect the correct target modules for GPT2ForQuestionAnswering.
    This function inspects the actual model structure to find Conv1D and Linear layers.
    """
    target_modules = []
    
    print("🔍 Analyzing model structure for RAVAN target modules...")
    
    # Find all Conv1D and Linear modules with their full paths
    adaptable_modules = []
    print("\n🔍 Searching for all Conv1D and Linear modules...")
    
    for name, module in model.named_modules():
        # GPT2 uses Conv1D instead of Linear for most layers
        if isinstance(module, nn.Linear):
            adaptable_modules.append(name)
            print(f"  ✓ Found Linear: {name} ({module.in_features} -> {module.out_features})")
        elif hasattr(module, 'weight') and hasattr(module, 'bias') and 'Conv1D' in str(type(module)):
            # This catches transformers.models.gpt2.modeling_gpt2.Conv1D
            adaptable_modules.append(name)
            # Conv1D weight shape is (out_features, in_features) - same as Linear
            #print(f"  ✓ Found Conv1D: {name} ({module.weight.shape[1]} -> {module.weight.shape[0]})")
    
    print(f"\nAll discovered adaptable modules ({len(adaptable_modules)}):")
    for i, name in enumerate(adaptable_modules, 1):
        print(f"  {i}. {name}")
    
    # Filter for attention and MLP modules (exclude qa_outputs for QA tasks)
    attention_keywords = ['attn', 'attention', 'c_attn', 'c_proj']
    mlp_keywords = ['mlp', 'fc', 'c_fc']
    
    for name in adaptable_modules:
        name_lower = name.lower()
        
        # Skip qa_outputs layer (we'll handle this separately)
        if 'qa_outputs' in name_lower:
            print(f"  Skipping QA output layer: {name}")
            continue
            
        # Include attention and MLP layers
        if any(keyword in name_lower for keyword in attention_keywords + mlp_keywords):
            target_modules.append(name)
            #print(f"  ✓ Selected for RAVAN: {name}")
    
    # If still no modules found, be more aggressive
    if not target_modules:
        print("⚠️  Still no modules found with keywords. Including ALL non-qa adaptable modules...")
        for name in adaptable_modules:
            if 'qa_outputs' not in name.lower() and 'lm_head' not in name.lower():
                target_modules.append(name)
                print(f"  ✓ Force-selected: {name}")
    
    print(f"\nFinal RAVAN target modules ({len(target_modules)}):")
    for i, name in enumerate(target_modules, 1):
        print(f"  {i}. {name}")
    
    return target_modules

def apply_ravan_to_model(model, config: RavanConfig):
    """
    Convert a model to use RAVAN layers.
    This replaces target modules with RAVAN layers.
    """
    # Auto-detect target modules if not provided
    if not config.target_modules:
        config.target_modules = get_gpt2_target_modules(model)
        if not config.target_modules:
            raise ValueError("No suitable target modules found for RAVAN adaptation")
    
    def _get_submodules(model, key):
        """Helper function to get parent, target, and target_name from a dot-separated key."""
        parent = model
        target_name = key
        target = model
        
        if "." in key:
            parent_key, target_name = key.rsplit(".", 1)
            parent = model
            for attr in parent_key.split("."):
                parent = getattr(parent, attr)
            target = getattr(parent, target_name)
        else:
            target = getattr(model, key)
            
        return parent, target, target_name
    
    def _is_adaptable_layer(module):
        """Check if a module is adaptable (Linear or Conv1D)."""
        return (isinstance(module, nn.Linear) or 
                (hasattr(module, 'weight') and hasattr(module, 'bias') and 'Conv1D' in str(type(module))))
    
    # Track which modules were replaced
    replaced_modules = []
    
    for target_module_name in config.target_modules:
        try:
            parent, target, target_name = _get_submodules(model, target_module_name)
            
            if _is_adaptable_layer(target):
                # Create RAVAN layer
                ravan_layer = RavanLayer(
                    base_layer=copy.deepcopy(target),  # Create a copy to avoid issues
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
                replaced_modules.append(target_module_name)
                print(f"✓ Replaced {target_module_name} with RAVAN layer")
                
        except Exception as e:
            print(f"⚠ Warning: Failed to replace {target_module_name}: {e}")
            continue
    
    if not replaced_modules:
        print("❌ Error: No modules were replaced with RAVAN layers!")
        
        # Debug: Show all adaptable modules
        adaptable_modules = []
        for name, module in model.named_modules():
            if _is_adaptable_layer(module):
                adaptable_modules.append(name)
        
        print(f"Available adaptable modules: {adaptable_modules}")
        print(f"Target modules we tried: {config.target_modules}")
        
        return model  # Return model unchanged
        
    else:
        print(f"✅ Successfully replaced {len(replaced_modules)} modules with RAVAN layers")
    
    return model

def create_ravan_config(
    rank: int = 8,
    lora_alpha: float = 32,
    lora_dropout: float = 0.1,
    num_heads: int = 4,
    b_var: float = 0.0,
    r_var: float = 0.02,
    a_var: float = 0.02,
    init_scheme: str = "random_normal",
    target_modules: Optional[List[str]] = None
) -> RavanConfig:
    """Create a RAVAN configuration object."""
    return RavanConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,  # Let apply_ravan_to_model auto-detect if None
        num_heads=num_heads,
        b_var=b_var,
        r_var=r_var,
        a_var=a_var,
        init_scheme=init_scheme
    )


def print_ravan_parameters(model):
    """Print information about RAVAN parameters in the model."""
    total_params = 0
    trainable_params = 0
    ravan_params = 0
    trainable_ravan_params = 0
    
    print("\n🔧 RAVAN Parameters Summary:")
    print("-" * 70)
    print(f"{'Parameter Name':<40} {'Shape':<15} {'Count':<10} {'Status'}")
    print("-" * 70)
    
    ravan_found = False
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        
        if param.requires_grad:
            trainable_params += param_count
            
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            ravan_found = True
            ravan_params += param_count
            status = "TRAINABLE" if param.requires_grad else "FROZEN"
            if param.requires_grad:
                trainable_ravan_params += param_count
            #print(f"{name:<40} {str(param.shape):<15} {param_count:<10,} {status}")
    
    if not ravan_found:
        print("⚠️  No RAVAN parameters found in model!")
        return
    
    print("-" * 70)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"RAVAN parameters: {ravan_params:,}")
    print(f"Trainable RAVAN parameters: {trainable_ravan_params:,}")
    print(f"Trainable ratio: {trainable_params/total_params:.4f}")
    print(f"RAVAN ratio: {ravan_params/total_params:.4f}")


def validate_ravan_setup(model):
    """Validate that RAVAN is properly set up on the model."""
    has_ravan_layers = False
    ravan_params_correct = True
    ravan_param_count = 0
    
    for name, param in model.named_parameters():
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            has_ravan_layers = True
            ravan_param_count += 1
            
            # Only R and scaling parameters should be trainable in RAVAN
            if ('ravan_R' in name or 'ravan_scaling' in name):
                if not param.requires_grad:
                    print(f"❌ Error: RAVAN parameter {name} should be trainable but is not")
                    ravan_params_correct = False
            else:
                # A and B parameters should be frozen in standard RAVAN
                if param.requires_grad:
                    print(f"ℹ️  Note: RAVAN parameter {name} is trainable (this may be intentional)")
    
    if not has_ravan_layers:
        print("❌ Error: No RAVAN layers found in model")
        print("Available modules:")
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                print(f"  {name}: {module}")
        return False
    
    if not ravan_params_correct:
        print("❌ Error: Some RAVAN parameters are not properly configured")
        return False
    
    print(f"✅ RAVAN setup validation passed ({ravan_param_count} RAVAN parameters found)")
    return True


def get_ravan_state_dict(model):
    """Extract RAVAN products (s_i * H_i) for exact aggregation."""
    ravan_state = {}
    
    # Find all H parameters and compute their products with scaling factors
    for name, param in model.named_parameters():
        if param.requires_grad and 'ravan_H' in name:  # Changed from ravan_R to ravan_H
            # Find the corresponding scaling parameter
            scaling_name = name.replace('ravan_H', 'ravan_scaling')
            scaling_param = None
            
            # Search for the scaling parameter
            for s_name, s_param in model.named_parameters():
                if s_name == scaling_name and s_param.requires_grad:
                    scaling_param = s_param
                    break
            
            if scaling_param is not None:
                # CORRECT: Compute and send the product s_i * H_i
                product = scaling_param.data * param.data  # s_i * H_i
                ravan_state[name] = product.detach().clone()
                
                #print(f"📤 Created product for {name} (scaling: {scaling_param.item():.4f})")
            else:
                # Fallback: send H_i with implicit scaling of 1.0
                print(f"⚠️  Warning: No scaling found for {name}, using H_i directly")
                ravan_state[name] = param.data.detach().clone()
    
    if not ravan_state:
        print("⚠️  Warning: No RAVAN H parameters found!")
        # Debug: Print all parameter names to help diagnose
        print("Available parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad and 'ravan' in name:
                print(f"  {name}: requires_grad={param.requires_grad}")
    else:
        print(f"📤 Extracted {len(ravan_state)} RAVAN products (s_i * H_i) for exact aggregation")
    
    return ravan_state

def load_ravan_state_dict(model, ravan_state_dict):
    """
    Load aggregated RAVAN products back into model with proper device handling.
    """
    if not ravan_state_dict:
        print_color("⚠️  Warning: Empty RAVAN state dict provided", "yellow")
        return
    
    loaded_count = 0
    model_device = next(model.parameters()).device  # Get model's device
    
    for name, aggregated_product in ravan_state_dict.items():
        if 'ravan_H' not in name:
            continue
            
        # Find the H parameter and its corresponding scaling parameter
        h_param = None
        scaling_param = None
        
        for param_name, param in model.named_parameters():
            if param_name == name:
                h_param = param
                scaling_name = name.replace('ravan_H', 'ravan_scaling')
                for s_name, s_param in model.named_parameters():
                    if s_name == scaling_name:
                        scaling_param = s_param
                        break
                break
        
        if h_param is not None and scaling_param is not None:
            with torch.no_grad():
                # Ensure aggregated product is on same device as model
                if aggregated_product.device != model_device:
                    aggregated_product = aggregated_product.to(model_device)
                
                # Load averaged product into H and reset scaling to 1.0
                h_param.copy_(aggregated_product)
                scaling_param.fill_(1.0)
                loaded_count += 1
                
                #print_color(f"  Loaded {name} and reset scaling to 1.0", "blue")
        else:
            print_color(f"⚠️  Warning: Could not find H or scaling parameter for {name}", "yellow")
    
    print_color(f"📥 Loaded {loaded_count} RAVAN products with scaling reset", "green")


def ensure_everything_on_device(model, optimizer, device):
    """
    The ultimate device fix - ensures model, optimizer, and all state on correct device.
    Call this after any parameter synchronization.
    """
    print_color(f"🔧 ULTIMATE DEVICE FIX: Moving everything to {device}", "cyan")
    
    # 1. Move model to device
    model = model.to(device)
    
    # 2. Move all model parameters and gradients
    for param in model.parameters():
        if param.device != device:
            param.data = param.data.to(device)
        if param.grad is not None and param.grad.device != device:
            param.grad = param.grad.to(device)
    
    # 3. Rebuild optimizer state on correct device
    if optimizer is not None:
        # Save current state
        param_groups = optimizer.param_groups
        state_dict = optimizer.state_dict()
        
        # Create new optimizer with same settings
        new_optimizer = type(optimizer)(
            model.parameters(),
            **{k: v for k, v in param_groups[0].items() if k != 'params'}
        )
        
        # Load state and move to device
        try:
            new_optimizer.load_state_dict(state_dict)
            # Force all state tensors to device
            for state in new_optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
        except:
            # If loading fails, start fresh (not ideal but safe)
            print_color("⚠️  Optimizer state reset due to device mismatch", "yellow")
        
        return model, new_optimizer
    
    return model, optimizer

def ensure_ravan_on_device(model, device):
    """Ensure all RAVAN parameters are on the specified device."""
    moved_count = 0
    
    for name, param in model.named_parameters():
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_H', 'ravan_B', 'ravan_scaling']):
            if param.device != device:
                # Move parameter data to correct device
                param.data = param.data.to(device)
                moved_count += 1
    
    if moved_count > 0:
        print(f"📱 Moved {moved_count} RAVAN parameters to {device}")

def print_color(text, color='yellow'):
    """Print colored text for better visibility."""
    colors = {
        'red': '\033[91m',
        'green': '\033[92m', 
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'purple': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[97m',
        'end': '\033[0m'
    }
    print(f"{colors.get(color, colors['yellow'])}{text}{colors['end']}")

def debug_ravan_parameters(model):
    """Debug function to print detailed information about RAVAN parameters."""
    print("\n" + "="*80)
    print("🔍 RAVAN PARAMETER DEBUG INFORMATION")
    print("="*80)
    
    ravan_params = []
    h_params = []
    scaling_params = []
    
    for name, param in model.named_parameters():
        if any(comp in name for comp in ['ravan_A', 'ravan_H', 'ravan_B', 'ravan_scaling']):
            ravan_params.append((name, param))
            if 'ravan_H' in name:
                h_params.append((name, param))
            elif 'ravan_scaling' in name:
                scaling_params.append((name, param))
    
    if not ravan_params:
        print("❌ NO RAVAN PARAMETERS FOUND!")
        return
    
    print(f"Found {len(ravan_params)} RAVAN parameters:")
    print(f"  - {len(h_params)} H parameters (trainable core matrices)")
    print(f"  - {len(scaling_params)} scaling parameters")
    
    # Show H and scaling pairs with their products
    print("\n🔍 H-Scaling pairs and products:")
    for h_name, h_param in h_params:
        scaling_name = h_name.replace('ravan_H', 'ravan_scaling')
        scaling_param = None
        
        for s_name, s_param in scaling_params:
            if s_name == scaling_name:
                scaling_param = s_param
                break
        
        if scaling_param is not None:
            product = scaling_param.data * h_param.data
            print(f"  {h_name}:")
            print(f"    H shape: {h_param.shape}, scaling: {scaling_param.item():.4f}")
            print(f"    Product (s*H) shape: {product.shape}, norm: {product.norm().item():.4f}")
        else:
            print(f"  {h_name}: ⚠️  NO MATCHING SCALING PARAMETER")

def apply_computational_heterogeneity(model, client_rank: int, total_clients: int, heterogeneity_type: str = "uniform"):
    """
    Apply computational heterogeneity by freezing heads based on client capacity.
    
    Args:
        model: Model with RAVAN layers
        client_rank: Client's rank (0 to total_clients-1)  
        total_clients: Total number of clients
        heterogeneity_type: "uniform", "bell_shaped", "skewed_right"
    """
    # Define capacity distributions (same as original paper)
    if heterogeneity_type == "uniform":
        capacities = [0.25, 0.5, 0.75, 1.0]
        proportions = [0.25, 0.25, 0.25, 0.25]
    elif heterogeneity_type == "bell_shaped":
        capacities = [0.25, 0.5, 0.75, 1.0]
        proportions = [0.15, 0.35, 0.35, 0.15]
    elif heterogeneity_type == "skewed_right":
        capacities = [0.25, 0.5, 0.75, 1.0]
        proportions = [0.40, 0.30, 0.20, 0.10]
    else:
        raise ValueError(f"Unknown heterogeneity type: {heterogeneity_type}")
    
    # Assign capacity to this client
    import numpy as np
    cum_props = np.cumsum(proportions)
    client_position = client_rank / total_clients
    
    capacity = capacities[-1]  # Default to full capacity
    for i, cum_prop in enumerate(cum_props):
        if client_position <= cum_prop:
            capacity = capacities[i]
            break
    
    print(f"Client {client_rank}: assigned capacity {capacity}")
    
    # Apply capacity constraint to all RAVAN layers
    ravan_layers_found = 0
    for name, module in model.named_modules():
        if isinstance(module, RavanLayer):
            module.freeze_heads_by_fraction(capacity, ranking_method="weight")
            ravan_layers_found += 1
    
    print(f"Applied capacity constraint to {ravan_layers_found} RAVAN layers")
    
    return capacity


# Test function to verify the fix
def test_gpt2_ravan_integration():
    """Test RAVAN integration with GPT2ForQuestionAnswering"""
    from transformers import GPT2ForQuestionAnswering
    
    print("🧪 Testing RAVAN integration with GPT2ForQuestionAnswering...")
    
    # Create model
    model = GPT2ForQuestionAnswering.from_pretrained("gpt2")
    print(f"Original model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Apply RAVAN
    config = create_ravan_config(rank=8, num_heads=4)
    model = apply_ravan_to_model(model, config)
    
    # Validate setup
    if validate_ravan_setup(model):
        print("✅ RAVAN setup successful!")
        print_ravan_parameters(model)
        
        # Test RAVAN state extraction
        ravan_state = get_ravan_state_dict(model)
        print(f"📊 RAVAN state dict contains {len(ravan_state)} parameters")
        
        return True
    else:
        print("❌ RAVAN setup failed!")
        return False


if __name__ == "__main__":
    # Run the test
    success = test_gpt2_ravan_integration()
    if success:
        print("\n🎉 RAVAN integration test completed successfully!")
    else:
        print("\n💥 RAVAN integration test failed!")