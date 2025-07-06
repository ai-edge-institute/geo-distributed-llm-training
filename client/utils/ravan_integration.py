"""
RAVAN Integration for the distributed training system.
This module provides functions to integrate RAVAN with the existing codebase.
"""

import torch
import torch.nn as nn
from client.utils.ravan_config import RavanConfig, get_ravan_model

def create_ravan_config(
    rank: int = 8,
    lora_alpha: float = 32,
    lora_dropout: float = 0.1,
    num_heads: int = 4,
    b_var: float = 0.0,
    r_var: float = 0.02,
    a_var: float = 0.02,
    init_scheme: str = "random_normal",
    target_modules: list = None
) -> RavanConfig:
    """
    Create a RAVAN configuration object.
    
    Args:
        rank: Low-rank dimension for each head
        lora_alpha: Scaling factor
        lora_dropout: Dropout probability  
        num_heads: Number of heads in RAVAN
        b_var: Variance for B matrix initialization
        r_var: Variance for R matrix initialization
        a_var: Variance for A matrix initialization
        init_scheme: Initialization scheme ('random_normal', 'gram_schmidt', 'constant', 'shared_subspace')
        target_modules: List of module names to apply RAVAN to
        
    Returns:
        RavanConfig object
    """
    if target_modules is None:
        # Default target modules for GPT-2 style models
        target_modules = ['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']
    
    return RavanConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        num_heads=num_heads,
        b_var=b_var,
        r_var=r_var,
        a_var=a_var,
        init_scheme=init_scheme
    )

def apply_ravan_to_model(model, ravan_config: RavanConfig):
    """
    Apply RAVAN to a model.
    
    Args:
        model: The model to apply RAVAN to
        ravan_config: RAVAN configuration
        
    Returns:
        Model with RAVAN applied
    """
    model = get_ravan_model(model, ravan_config)
    
    # Set requires_grad=False for all non-RAVAN parameters
    for name, param in model.named_parameters():
        if not any(ravan_param in name for ravan_param in ['ravan_R', 'ravan_scaling']):
            param.requires_grad = False
        else:
            param.requires_grad = True
    
    return model

def print_ravan_parameters(model):
    """Print information about RAVAN parameters in the model."""
    total_params = 0
    trainable_params = 0
    ravan_params = 0
    
    print("\nRAVAN Parameters:")
    print("-" * 50)
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        
        if param.requires_grad:
            trainable_params += param_count
            
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            ravan_params += param_count
            if param.requires_grad:
                print(f"  {name}: {param.shape} ({param_count:,} params)")
    
    print("-" * 50)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"RAVAN parameters: {ravan_params:,}")
    print(f"Trainable ratio: {trainable_params/total_params:.4f}")
    print(f"RAVAN ratio: {ravan_params/total_params:.4f}")

def count_ravan_parameters(model):
    """
    Count RAVAN parameters in the model.
    
    Returns:
        tuple: (total_params, trainable_params, ravan_params)
    """
    total_params = 0
    trainable_params = 0
    ravan_params = 0
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        
        if param.requires_grad:
            trainable_params += param_count
            
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            ravan_params += param_count
    
    return total_params, trainable_params, ravan_params

def get_ravan_state_dict(model):
    """
    Extract only RAVAN parameters from model state dict.
    
    Returns:
        dict: State dict containing only RAVAN parameters
    """
    ravan_state = {}
    for name, param in model.named_parameters():
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            ravan_state[name] = param.data.clone()
    return ravan_state

def load_ravan_state_dict(model, ravan_state_dict):
    """
    Load RAVAN parameters into model.
    
    Args:
        model: Model to load parameters into
        ravan_state_dict: State dict containing RAVAN parameters
    """
    model_state = model.state_dict()
    for name, param in ravan_state_dict.items():
        if name in model_state:
            model_state[name].copy_(param)
        else:
            print(f"Warning: {name} not found in model state dict")

def validate_ravan_setup(model):
    """
    Validate that RAVAN is properly set up on the model.
    
    Returns:
        bool: True if RAVAN is properly configured
    """
    has_ravan_layers = False
    ravan_params_trainable = True
    non_ravan_params_frozen = True
    
    for name, param in model.named_parameters():
        if any(ravan_component in name for ravan_component in ['ravan_A', 'ravan_R', 'ravan_B', 'ravan_scaling']):
            has_ravan_layers = True
            # Only R and scaling parameters should be trainable in RAVAN
            if ('ravan_R' in name or 'ravan_scaling' in name):
                if not param.requires_grad:
                    print(f"Warning: RAVAN parameter {name} is not trainable")
                    ravan_params_trainable = False
            else:
                # A and B parameters should be frozen in standard RAVAN
                if param.requires_grad:
                    print(f"Note: RAVAN parameter {name} is trainable (this may be intentional)")
        else:
            # Non-RAVAN parameters should be frozen
            if param.requires_grad and 'ravan' not in name:
                non_ravan_params_frozen = False
    
    if not has_ravan_layers:
        print("Error: No RAVAN layers found in model")
        return False
    
    if not ravan_params_trainable:
        print("Error: Some RAVAN parameters are not properly configured as trainable")
        return False
    
    print("✓ RAVAN setup validation passed")
    return True

# Compatibility functions for the existing codebase
def replace_lora_with_ravan(model, num_heads=4, r_var=0.02, init_scheme="random_normal"):
    """
    Replace existing LoRA layers with RAVAN layers.
    This is useful for converting an already LoRA-adapted model to RAVAN.
    """
    # This function would need to be implemented based on the specific
    # structure of your existing LoRA implementation
    pass