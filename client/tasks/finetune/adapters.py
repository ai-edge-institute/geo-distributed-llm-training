"""Adapters of the finetuning task (issue #12, 3b.2): PEFT LoRA, RAVAN, hybrid LoRA.

Carried over from the finetuning branch's ``client/train.py`` (``setup_adaptation_method``, the hybrid
LoRA optimizers, ``sync_optimizer_with_model_parameters``) and ``client/utils/training_utils.py``
(``set_requires_grad``, ``calculate_adaptation_parameters``). The RAVAN layers themselves stay in
``client/utils/ravan_integration.py``. The hyper-parameters come from ``config.adaptation`` (defaults: the
values the branch hard-coded); the default target modules depend on the model and the task
(``default_target_modules``; question answering on GPT-2 detects them with ``get_gpt2_target_modules``).
"""

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from client.utils.config import AdaptationEnum, FinetuneTaskEnum, HybridLoraConfig, is_llama
from client.utils.ravan_integration import (
    create_ravan_config,
    apply_ravan_to_model,
    print_ravan_parameters,
    validate_ravan_setup,
)
from client.utils.training_utils import configure_optimizers
from client.utils.utils import print_color

# Default target modules (PEFT-style suffixes) per model family
GPT2_TARGET_MODULES = ['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']
LLAMA_TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def get_gpt2_target_modules(model):
    """
    Automatically detect the correct target modules for GPT2ForQuestionAnswering.
    This function inspects the actual model structure to find Conv1D and Linear layers.
    The default target modules of question answering on GPT-2, for LoRA, hybrid LoRA and RAVAN alike (it
    lived in client/utils/ravan_integration.py, which falls back to it when a RAVAN config has none).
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


def default_target_modules(model, config):
    """The modules an adapter wraps when ``adaptation.target_modules`` is not set."""
    if is_llama(config):
        print_color(f"LLaMA: targeting {len(LLAMA_TARGET_MODULES)} module types", "cyan")
        return list(LLAMA_TARGET_MODULES)
    if config.finetune_task == FinetuneTaskEnum.question_answering:
        # GPT2ForQuestionAnswering has transformer layers under 'transformer.h.{layer_num}'
        print_color("📋 Auto-detecting target modules for QA task...", "cyan")
        target_modules = get_gpt2_target_modules(model)
        print_color(f"QnA mode: Targeting {len(target_modules)} modules", "cyan")
        return target_modules
    # TEXT_GENERATION on the nanoGPT-style GPT-2 of client/model/gpt2.py
    target_modules = list(GPT2_TARGET_MODULES)
    print_color(f"Text generation mode: Targeting {len(target_modules)} modules", "cyan")
    return target_modules


def setup_adaptation(model, adaptation, config):
    """Wrap ``model`` with the adapter of ``adaptation`` (an ``AdaptationConfig``) and return it.

    For question answering the QA head (``qa_outputs``) is made trainable as well.
    """
    method = adaptation.method
    if adaptation.target_modules:
        target_modules = list(adaptation.target_modules)
        print_color(f"Configured target modules: {target_modules}", "cyan")
    else:
        target_modules = default_target_modules(model, config)

    if method == AdaptationEnum.ravan:
        ravan_config = create_ravan_config(
            rank=adaptation.r,  # Low-rank dimension
            lora_alpha=adaptation.lora_alpha,  # Scaling factor
            lora_dropout=adaptation.lora_dropout,  # Dropout
            num_heads=adaptation.ravan_num_heads,  # RAVAN-specific: number of heads
            b_var=adaptation.ravan_b_var,
            r_var=adaptation.ravan_r_var,
            a_var=adaptation.ravan_a_var,
            init_scheme=adaptation.ravan_init_scheme,  # Initialization scheme
            target_modules=target_modules,  # Task-specific target modules
        )

        if not target_modules:
            raise ValueError("No suitable target modules found for RAVAN adaptation")

        # Apply RAVAN to the model
        model = apply_ravan_to_model(model, ravan_config)

        # Validate RAVAN setup
        if not validate_ravan_setup(model):
            raise RuntimeError("RAVAN setup validation failed")

        # Print RAVAN parameter information
        print_ravan_parameters(model)

    elif method in (AdaptationEnum.lora, AdaptationEnum.hybrid_lora):
        # Hybrid LoRA wraps the model exactly like LoRA; the task then alternates between the
        # adapter (LoRA) phase and the backbone (LLM) phase.
        lora_config = LoraConfig(
            r=adaptation.r,
            lora_alpha=adaptation.lora_alpha,
            lora_dropout=adaptation.lora_dropout,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)

    else:
        raise ValueError(f"Unknown adaptation method: {method}")

    # Enable QA output layer training for question answering task
    if config.finetune_task == FinetuneTaskEnum.question_answering:
        print_color("Enabling QA output layers for training...", "yellow")
        qa_params_found = False

        for name, param in model.named_parameters():
            # GPT2ForQuestionAnswering / LlamaForQuestionAnswering have a 'qa_outputs' layer
            if 'qa_outputs' in name:
                print_color(f"  {name}: requires_grad = {param.requires_grad} -> True", 'green')
                param.requires_grad = True
                qa_params_found = True

        if not qa_params_found:
            print_color("Warning: No qa_outputs layer found. Model structure:", "red")
            for name, _ in model.named_parameters():
                if 'qa' in name.lower() or 'output' in name.lower():
                    print_color(f"  Found: {name}", "yellow")

    return model


def set_requires_grad(model, lora=True, llm=True):
    """
    Toggle which parameter group is trainable (hybrid LoRA alternates between them).

    LoRA adapter parameters (name contains 'lora') and the question-answering head
    (name contains 'qa_output', i.e. GPT2ForQuestionAnswering.qa_outputs, which is not
    pretrained and therefore always trains together with the adapters) get
    requires_grad=lora; every other (backbone) parameter gets requires_grad=llm.
    """
    for name, param in model.named_parameters():
        if 'lora' in name or 'qa_output' in name:
            param.requires_grad = lora
        else:
            param.requires_grad = llm


def calculate_adaptation_parameters(model, adaptation_method):
    """Calculate trainable parameter counts for computational cost metric"""
    total_params = 0
    trainable_params = 0
    adaptation_params = 0

    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count

        if param.requires_grad:
            trainable_params += param_count

            # Count adaptation-specific parameters
            if adaptation_method in ('lora', 'hybrid_lora'):
                if any(lora_key in name for lora_key in ['lora_A', 'lora_B']):
                    adaptation_params += param_count
            elif adaptation_method == 'ravan':
                if any(ravan_key in name for ravan_key in ['lora_A_', 'lora_R_', 'lora_B_', 'lora_scaling_']):
                    adaptation_params += param_count

    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'adaptation_parameters': adaptation_params,
        'adaptation_ratio': adaptation_params / total_params if total_params > 0 else 0.0
    }


class HybridOptimizer:
    """The two optimizers of hybrid LoRA behind one optimizer interface.

    The LoRA phase trains the adapters (and the QA head) with the backbone frozen; the LLM phase trains
    the backbone with the adapters frozen. Each phase has its own AdamW (created as on the finetuning
    branch: the LLM optimizer first, then the LoRA optimizer). The generic loop sees the active one
    (``param_groups``, ``step``, ``zero_grad``, ``state_dict``); the task switches the phase.
    """

    def __init__(self, llm_optimizer, lora_optimizer):
        self.llm_optimizer = llm_optimizer
        self.lora_optimizer = lora_optimizer
        self.active = lora_optimizer
        self.phase = "lora"

    def use(self, phase):
        self.phase = phase
        self.active = self.lora_optimizer if phase == "lora" else self.llm_optimizer

    @property
    def param_groups(self):
        return self.active.param_groups

    @property
    def state(self):
        return self.active.state

    def step(self, *args, **kwargs):
        return self.active.step(*args, **kwargs)

    def zero_grad(self, set_to_none=True):
        return self.active.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.active.state_dict()

    def load_state_dict(self, state_dict):
        return self.active.load_state_dict(state_dict)

    def which(self, state_dict):
        """``"lora"`` or ``"llm"``: the optimizer whose parameter groups have the sizes of ``state_dict``'s (an
        optimizer state written by a version that stored the active optimizer only); None when both or neither fit."""
        sizes = [len(g["params"]) for g in state_dict.get("param_groups", [])]
        fits = [phase for phase, opt in (("lora", self.lora_optimizer), ("llm", self.llm_optimizer))
                if sizes == [len(g["params"]) for g in opt.param_groups]]
        return fits[0] if len(fits) == 1 else None


def build_hybrid_optimizer(model, config, device_type):
    """The two hybrid-LoRA optimizers; leaves the model in the LoRA phase."""
    set_requires_grad(model, lora=False, llm=True)
    llm_optimizer = configure_optimizers(
        model,
        config.weight_decay,
        config.learning_rate,
        (config.beta1, config.beta2),
        device_type,
        print_info=True,
    )
    set_requires_grad(model, lora=True, llm=False)
    lora_optimizer = configure_optimizers(
        model,
        config.weight_decay,
        config.learning_rate,
        (config.beta1, config.beta2),
        device_type,
        print_info=True,
    )
    return HybridOptimizer(llm_optimizer, lora_optimizer)


def hybrid_lora_phase_iters(config):
    return (
        config.hybrid_lora.lora_phase_iters
        if config.hybrid_lora is not None
        else HybridLoraConfig().lora_phase_iters
    )


def sync_optimizer_with_model_parameters(optimizer, model, target_device):
    """
    Comprehensive optimizer device synchronization.
    This ensures ALL optimizer state tensors are on the correct device.
    (Called before a RAVAN state is loaded, as on the finetuning branch.)
    """
    print_color(f"🔧 Moving all optimizer state to {target_device}", "blue")

    moved_tensors = 0

    # 1. Ensure all model parameters are on target device
    for param in model.parameters():
        if param.device != target_device:
            param.data = param.data.to(target_device)
            moved_tensors += 1
        if param.grad is not None and param.grad.device != target_device:
            param.grad = param.grad.to(target_device)
            moved_tensors += 1

    # 2. Move ALL optimizer state tensors to target device
    for param_group in optimizer.param_groups:
        for param in param_group['params']:
            if param in optimizer.state:
                param_state = optimizer.state[param]

                # Move ALL state tensors (exp_avg, exp_avg_sq, etc.)
                for key, value in param_state.items():
                    if isinstance(value, torch.Tensor):
                        if value.device != target_device:
                            param_state[key] = value.to(target_device)
                            moved_tensors += 1

    # 3. Double-check for any remaining mismatches
    device_issues = 0
    for param_group in optimizer.param_groups:
        for param in param_group['params']:
            # Check parameter device
            if param.device != target_device:
                param.data = param.data.to(target_device)
                device_issues += 1

            # Check gradient device
            if param.grad is not None and param.grad.device != target_device:
                param.grad = param.grad.to(target_device)
                device_issues += 1

            # Check optimizer state device
            if param in optimizer.state:
                param_state = optimizer.state[param]
                for key, value in param_state.items():
                    if isinstance(value, torch.Tensor) and value.device != target_device:
                        param_state[key] = value.to(target_device)
                        device_issues += 1

    if moved_tensors > 0:
        print_color(f"✅ Moved {moved_tensors} tensors to {target_device}", "green")

    if device_issues > 0:
        print_color(f"🔧 Fixed {device_issues} remaining device issues", "yellow")
    else:
        print_color(f"✅ All optimizer state confirmed on {target_device}", "green")
