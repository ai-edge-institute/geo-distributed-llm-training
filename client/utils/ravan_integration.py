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
            elif 'Conv1D' in str(type(base_layer)):
                # Conv1D in transformers: weight.shape = (out_features, in_features)
                # but the input/output semantics are: input=weight.shape[1], output=weight.shape[0]
                # However, looking at the error, we need to swap this
                in_features, out_features = base_layer.weight.shape  # SWAPPED!
                print(f"Conv1D: weight.shape={base_layer.weight.shape}, using {in_features} -> {out_features}")
            else:
                out_features, in_features = base_layer.weight.shape
        else:
            raise ValueError("Base layer must have weight attribute")
        
        # Create RAVAN parameters for each head
        self.ravan_A = nn.ParameterDict()
        self.ravan_R = nn.ParameterDict()
        self.ravan_B = nn.ParameterDict()
        self.ravan_scaling = nn.ParameterDict()
        
        for i in range(num_heads):
            head_name = f"head_{i}"
            
            # Initialize A, R, B matrices for each head
            self.ravan_A[head_name] = nn.Parameter(
                torch.randn(r, in_features) * a_var,
                requires_grad=False  # A is frozen in standard RAVAN
            )
            self.ravan_R[head_name] = nn.Parameter(
                torch.randn(r, r) * r_var,
                requires_grad=True   # R is trainable
            )
            self.ravan_B[head_name] = nn.Parameter(
                torch.randn(out_features, r) * b_var,
                requires_grad=False  # B is frozen in standard RAVAN
            )
            # Trainable scaling factor for each head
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
        
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                self.ravan_B[head_name].data = q[:, i * self.r : (i + 1) * self.r].clone()
                self.ravan_A[head_name].data = A_all[i * self.r : (i + 1) * self.r, :].clone()
    
    def _constant_init(self, in_features, out_features):
        """Initialize all heads with the same values."""
        B_shared = torch.randn(out_features, self.r) * self.b_var
        A_shared = torch.randn(self.r, in_features) * self.a_var
        
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                self.ravan_B[head_name].data = B_shared.clone()
                self.ravan_A[head_name].data = A_shared.clone()
    
    def _shared_subspace_init(self, in_features, out_features):
        """Initialize heads in a shared subspace."""
        M = torch.randn(out_features, self.r)
        N = torch.randn(self.r, in_features)
        
        with torch.no_grad():
            for i in range(self.num_heads):
                head_name = f"head_{i}"
                R_i = torch.eye(self.r) + 0.01 * torch.randn(self.r, self.r)
                self.ravan_B[head_name].data = (M @ R_i * self.b_var).clone()
                self.ravan_A[head_name].data = (R_i @ N * self.a_var).clone()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RAVAN layer."""
        # Get the device from input tensor
        device = x.device
        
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
            R_i = self.ravan_R[head_name]
            B_i = self.ravan_B[head_name]
            scaling_i = self.ravan_scaling[head_name]
            
            # Ensure all tensors are on the same device as input
            if A_i.device != device:
                A_i = A_i.to(device)
            if R_i.device != device:
                R_i = R_i.to(device)
            if B_i.device != device:
                B_i = B_i.to(device)
            if scaling_i.device != device:
                scaling_i = scaling_i.to(device)
            
            # Compute B_i @ R_i @ A_i @ x with scaling
            update = F.linear(x, A_i)  # A_i @ x
            update = F.linear(update, R_i)  # R_i @ (A_i @ x)  
            update = F.linear(update, B_i)  # B_i @ (R_i @ A_i @ x)
            update = scaling_i * update  # Apply trainable scaling
            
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
            print(f"  ✓ Found Conv1D: {name} ({module.weight.shape[1]} -> {module.weight.shape[0]})")
    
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
            print(f"  ✓ Selected for RAVAN: {name}")
    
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
            print(f"{name:<40} {str(param.shape):<15} {param_count:<10,} {status}")
    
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
    """Extract only RAVAN trainable parameters from model state dict."""
    ravan_state = {}
    
    for name, param in model.named_parameters():
        # Only include trainable RAVAN parameters (R and scaling)
        if param.requires_grad and any(ravan_component in name for ravan_component in ['ravan_R', 'ravan_scaling']):
            # Ensure the tensor is detached and cloned to avoid gradient tracking issues
            ravan_state[name] = param.data.detach().clone()
    
    if not ravan_state:
        print("⚠️  Warning: No trainable RAVAN parameters found!")
    else:
        print(f"📤 Extracted {len(ravan_state)} RAVAN parameters for synchronization")
    
    return ravan_state


def load_ravan_state_dict(model, ravan_state_dict):
    """Load RAVAN parameters into model."""
    if not ravan_state_dict:
        print("⚠️  Warning: Empty RAVAN state dict provided")
        return
    
    model_state = model.state_dict()
    loaded_count = 0
    
    for name, param in ravan_state_dict.items():
        if name in model_state:
            # Ensure the tensor is on the correct device
            target_device = model_state[name].device
            if param.device != target_device:
                param = param.to(target_device)
            
            model_state[name].copy_(param)
            loaded_count += 1
        else:
            print(f"⚠️  Warning: {name} not found in model state dict")
    
    print(f"📥 Loaded {loaded_count} RAVAN parameters")


def ensure_ravan_on_device(model, device):
    """Ensure all RAVAN parameters are on the specified device."""
    moved_count = 0
    for name, param in model.named_parameters():
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            if param.device != device:
                param.data = param.data.to(device)
                moved_count += 1
    
    if moved_count > 0:
        print(f"📱 Moved {moved_count} RAVAN parameters to {device}")


def debug_ravan_parameters(model):
    """Debug function to print detailed information about RAVAN parameters."""
    print("\n" + "="*80)
    print("🔍 RAVAN PARAMETER DEBUG INFORMATION")
    print("="*80)
    
    ravan_params = []
    for name, param in model.named_parameters():
        if any(comp in name for comp in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            ravan_params.append((name, param))
    
    if not ravan_params:
        print("❌ NO RAVAN PARAMETERS FOUND!")
        print("\nAll model parameters:")
        for name, param in model.named_parameters():
            print(f"  {name}: {param.shape}, requires_grad={param.requires_grad}")
        return
    
    print(f"Found {len(ravan_params)} RAVAN parameters:")
    for name, param in ravan_params:
        print(f"  {name}:")
        print(f"    Shape: {param.shape}")
        print(f"    Device: {param.device}")
        print(f"    Requires grad: {param.requires_grad}")
        print(f"    Dtype: {param.dtype}")
        print(f"    Mean: {param.mean().item():.6f}")
        print(f"    Std: {param.std().item():.6f}")
        print()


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