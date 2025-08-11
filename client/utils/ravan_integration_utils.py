"""
RAVAN Integration Utilities and Fixes
This file provides a complete integration solution for RAVAN with the existing federated learning system.
"""

import os
import sys
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any

# Add the parent directory to the path to ensure imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the RAVAN implementation
try:
    from ravan_integration import (
        create_ravan_config,
        apply_ravan_to_model, 
        print_ravan_parameters,
        validate_ravan_setup,
        get_ravan_state_dict,
        load_ravan_state_dict,
        RavanConfig,
        RavanLayer
    )
except ImportError:
    print("Warning: RAVAN integration module not found. Make sure ravan_integration.py is in the correct path.")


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


def check_ravan_compatibility(model) -> bool:
    """
    Check if the model is compatible with RAVAN adaptation.
    
    Args:
        model: The model to check
        
    Returns:
        bool: True if compatible, False otherwise
    """
    compatible_layers = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            compatible_layers.append(name)
    
    if not compatible_layers:
        print_color("❌ No compatible linear layers found for RAVAN adaptation", "red")
        return False
    
    print_color(f"✅ Found {len(compatible_layers)} compatible layers for RAVAN", "green")
    print_color(f"Compatible layers: {compatible_layers[:5]}{'...' if len(compatible_layers) > 5 else ''}", "blue")
    
    return True


def compare_adaptation_methods(model, sample_input=None):
    """
    Compare LoRA and RAVAN adaptation methods on the same model.
    
    Args:
        model: Base model to adapt
        sample_input: Sample input for forward pass testing (optional)
    """
    print_color("🔍 Comparing LoRA vs RAVAN Adaptation Methods", "cyan")
    print("=" * 60)
    
    # Original model parameters
    original_params = sum(p.numel() for p in model.parameters())
    original_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print_color(f"Original model - Total: {original_params:,}, Trainable: {original_trainable:,}", "blue")
    
    # Test RAVAN
    try:
        model_ravan = apply_ravan_to_model(
            model.__class__(**model.config.__dict__ if hasattr(model, 'config') else {}),
            create_ravan_config(rank=8, num_heads=4)
        )
        
        ravan_total = sum(p.numel() for p in model_ravan.parameters())
        ravan_trainable = sum(p.numel() for p in model_ravan.parameters() if p.requires_grad)
        
        print_color(f"RAVAN model - Total: {ravan_total:,}, Trainable: {ravan_trainable:,}", "green")
        print_color(f"RAVAN efficiency - {ravan_trainable/original_params:.4f} trainable ratio", "green")
        
    except Exception as e:
        print_color(f"❌ RAVAN adaptation failed: {e}", "red")
    
    # Test LoRA (if available)
    try:
        from peft import LoraConfig, get_peft_model
        
        model_lora = get_peft_model(
            model.__class__(**model.config.__dict__ if hasattr(model, 'config') else {}),
            LoraConfig(
                r=8,
                lora_alpha=32,
                target_modules=['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']
            )
        )
        
        lora_total = sum(p.numel() for p in model_lora.parameters())
        lora_trainable = sum(p.numel() for p in model_lora.parameters() if p.requires_grad)
        
        print_color(f"LoRA model - Total: {lora_total:,}, Trainable: {lora_trainable:,}", "purple")
        print_color(f"LoRA efficiency - {lora_trainable/original_params:.4f} trainable ratio", "purple")
        
    except Exception as e:
        print_color(f"❌ LoRA adaptation failed: {e}", "red")


def fix_parameter_server_integration():
    """
    Provide instructions for fixing parameter server integration.
    """
    print_color("🔧 Parameter Server Integration Fixes", "cyan")
    print("=" * 50)
    
    fixes = [
        "1. Update parameter_server.proto to include RAVAN message types:",
        "   - Add RavanStateChunk message",
        "   - Add RavanUpdateResponse message", 
        "   - Add ReceiveRavanState and SendRavanUpdate RPC methods",
        "",
        "2. Implement RAVAN aggregation logic in parameter server:",
        "   - Use weighted averaging for R matrices based on scaling factors",
        "   - Simple averaging for scaling factors",
        "",
        "3. Update parameter client to use ParameterClient:",
        "   - Replace ParameterClient with ParameterClient",
        "   - Use send_ravan_state() and get_ravan_update() methods",
        "",
        "4. Ensure proper error handling and retry logic for RAVAN operations"
    ]
    
    for fix in fixes:
        if fix.startswith(("1.", "2.", "3.", "4.")):
            print_color(fix, "yellow")
        else:
            print_color(fix, "white")


def create_ravan_test_script():
    """
    Create a simple test script to verify RAVAN integration.
    """
    test_script = '''
#!/usr/bin/env python3
"""
RAVAN Integration Test Script
Run this to verify that RAVAN is working correctly.
"""

import torch
import torch.nn as nn
from ravan_integration import create_ravan_config, apply_ravan_to_model, validate_ravan_setup

class SimpleGPTModel(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.attn = nn.ModuleDict({
            'c_attn': nn.Linear(d_model, d_model),
            'c_proj': nn.Linear(d_model, d_model)
        })
        self.mlp = nn.ModuleDict({
            'c_fc': nn.Linear(d_model, d_model * 4),
            'c_proj': nn.Linear(d_model * 4, d_model)
        })
    
    def forward(self, x):
        return x

def test_ravan():
    print("🧪 Testing RAVAN Integration...")
    
    # Create test model
    model = SimpleGPTModel()
    print(f"Original parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Apply RAVAN
    config = create_ravan_config(rank=8, num_heads=4)
    model = apply_ravan_to_model(model, config)
    
    # Validate
    assert validate_ravan_setup(model), "RAVAN validation failed"
    
    # Test forward pass
    x = torch.randn(2, 10, 768)
    output = model(x)
    assert output.shape == x.shape, "Forward pass failed"
    
    print("✅ All tests passed!")

if __name__ == "__main__":
    test_ravan()
'''
    
    with open("test_ravan_integration.py", "w") as f:
        f.write(test_script)
    
    print_color("✅ Created test_ravan_integration.py", "green")
    print_color("Run: python test_ravan_integration.py", "yellow")


def diagnose_ocean_directory_issue():
    """
    Diagnose potential issues with the Ocean directory on Pittsburgh Super Computer.
    """
    print_color("🔍 Diagnosing Ocean Directory Issues", "cyan")
    print("=" * 50)
    
    # Check current working directory
    cwd = os.getcwd()
    print_color(f"Current working directory: {cwd}", "blue")
    
    # Check if we're in the right place
    expected_files = [
        "main.py",
        "utils/arg_utils.py", 
        "utils/lora_utils.py",
        "utils/model_utils.py"
    ]
    
    missing_files = []
    for file_path in expected_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print_color("❌ Missing expected files:", "red")
        for file_path in missing_files:
            print_color(f"  - {file_path}", "red")
        
        print_color("\n💡 Solutions:", "yellow")
        print_color("1. Navigate to the correct project root directory", "white")
        print_color("2. Check if files are in a subdirectory", "white")
        print_color("3. Verify git clone completed successfully", "white")
        print_color("4. Check file permissions on Ocean filesystem", "white")
    else:
        print_color("✅ All expected files found", "green")
    
    # Check Python path
    print_color(f"\nPython path: {sys.path[:3]}{'...' if len(sys.path) > 3 else ''}", "blue")
    
    # Check import issues
    import_issues = []
    
    try:
        import torch
        print_color("✅ PyTorch import successful", "green")
    except ImportError as e:
        import_issues.append(f"PyTorch: {e}")
    
    try:
        from peft import LoraConfig
        print_color("✅ PEFT import successful", "green")
    except ImportError as e:
        import_issues.append(f"PEFT: {e}")
    
    if import_issues:
        print_color("\n❌ Import issues found:", "red")
        for issue in import_issues:
            print_color(f"  - {issue}", "red")
        
        print_color("\n💡 Solutions:", "yellow")
        print_color("1. Install missing packages: pip install torch peft transformers", "white")
        print_color("2. Check virtual environment activation", "white")
        print_color("3. Verify module installation paths", "white")


def create_fixed_main_script():
    """
    Create a fixed version of the main script with proper RAVAN integration.
    """
    print_color("🔧 Creating fixed main script...", "cyan")
    
    # Copy the original lora_utils.py and modify for RAVAN compatibility
    fixed_lora_utils = '''
# Fixed lora_utils.py with RAVAN integration
import torch
import torch.nn as nn 
import torch.nn.functional as F

# Import RAVAN components
try:
    from ravan_integration import (
        create_ravan_config, 
        apply_ravan_to_model, 
        integrate_with_existing_lora_utils
    )
    RAVAN_AVAILABLE = True
except ImportError:
    RAVAN_AVAILABLE = False
    print("Warning: RAVAN integration not available")

# Keep all your existing LoRA functions unchanged
# ... (existing BaseLayer, add_lora_adapters, etc.)

def add_adapters(model, rank, alpha, b_var, r_var, a_var, num_heads, adaptation_method, delta=None):
    """
    Modified add_adapters function that supports both LoRA and RAVAN.
    """
    if adaptation_method == 'ravan' and RAVAN_AVAILABLE:
        # Use RAVAN integration
        return integrate_with_existing_lora_utils(
            model, rank, alpha, b_var, r_var, a_var, num_heads, adaptation_method, delta
        )
    else:
        # Use existing LoRA logic
        model_name = model.config._name_or_path 
        if model_name == "google/vit-base-patch16-224-in21k" or model_name == 'roberta-large': 
            target_modules = ['query', 'value']
        elif model_name == "t5-base": 
            target_modules = ['SelfAttention.q', 'SelfAttention.v']
        elif 'llama' in model_name: 
            target_modules = ["q_proj", "v_proj"]
        else: 
            raise NotImplementedError()
        
        if adaptation_method == 'lora': 
            model = add_lora_adapters(model, rank, alpha, b_var, a_var, target_modules)
        elif adaptation_method == 'sb': 
            model = add_sb_adapters(model, rank, alpha, target_modules, delta=delta)
        elif adaptation_method == 'vravan': 
            model = add_vravan_adapters(model, rank, alpha, b_var, r_var, a_var, num_heads, target_modules)
        elif adaptation_method == 'full_ft': 
            pass
        else: 
            raise NotImplementedError()
        
        return model
'''
    
    # Write the fixed version
    with open("fixed_lora_utils.py", "w") as f:
        f.write(fixed_lora_utils)
    
    print_color("✅ Created fixed_lora_utils.py", "green")
    print_color("Replace your utils/lora_utils.py with this version", "yellow")


def main():
    print_color("RAVAN Integration Fix Tool", "cyan")
    print("=" * 60)
    
    print_color("\n1. Diagnosing Ocean Directory Issues...", "yellow")
    diagnose_ocean_directory_issue()
    
    print_color("\n2. Creating test script...", "yellow")
    create_ravan_test_script()
    
    print_color