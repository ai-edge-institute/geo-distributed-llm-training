import torch
import sys
import os
import inspect
sys.path.append('../')
from utils.utils import print_color

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig

# Define a random seed for initializing the model
# Note: The DataLoader will use its own internal random seed
RANDOM_SEED = 42

    
def initialize_model(model_args, init_from, out_dir, device, print_info=False):
    if init_from == 'scratch':
        torch.manual_seed(RANDOM_SEED) # ensure every worker/ps has the same initialization

        print_color("Initializing a new model from scratch", 'yellow') if print_info else None
        if model_args['vocab_size'] is None:
            print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)") if print_info else None
            model_args['vocab_size'] = 50304
        gptconf = ModelConfig(**model_args) # Update the model configuration based on the provided arguments
        model = GPT(gptconf)
    elif init_from == 'resume':
        print_color(f"Resuming training from {out_dir}", 'yellow') if print_info else None
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, map_location=device)
        checkpoint_model_args = checkpoint['model_args']
        # force these config attributes to be equal otherwise we can't even resume training
        # the rest of the attributes (e.g. dropout) can stay as desired from command line
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = checkpoint_model_args[k]
        gptconf = ModelConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        # fix the keys of the state dictionary :(
        # honestly no idea how checkpoints sometimes get this prefix, have to debug more
        unwanted_prefix = '_orig_mod.'
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
    elif init_from.startswith('gpt2'):
        print_color(f"Initializing from OpenAI GPT-2 weights: {init_from}", 'yellow') if print_info else None
        override_args = dict(dropout=model_args['dropout'])
        model = GPT.from_pretrained(init_from, override_args)
        # read off the created config params, so we can store them into checkpoint correctly
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = getattr(model.config, k)
    else:
        raise ValueError("Unknown value for init_from")
    # crop down the bock size (i.e., context length) if necessary
    block_size = model_args['block_size']
    if block_size < model.config.block_size:
        model.crop_block_size(block_size)
        model_args['block_size'] = block_size
    model.to(device)

    return model, checkpoint if init_from == 'resume' else None

def print_layer_params(model, layer_idx = 1):
    """
    Selects one layer from the model and outputs its parameters. To check if all workers are
    running with the same initialization, we can compare the parameters of the selected layer.

    Parameters:
    model (torch.nn.Module): The deep neural network model.

    Returns:
    dict: Parameters of the randomly selected layer.
    """
    layers = list(model.named_parameters())
    if not layers:
        raise ValueError("The model has no parameters.")
    
    layer_name, params = layers[layer_idx]

    
    try:
        local_rank = os.environ['LOCAL_RANK']
    except KeyError:
        local_rank = None

    if local_rank is None:
        print_color(f"On worker {local_rank}: Selected layer {layer_name} - parameters {params}")
    else:
        print_color(f"On single worker or PS: Selected layer {layer_name} - parameters {params}")

    return

def configure_optimizers(model, weight_decay, learning_rate, betas, device_type, print_info=False):
    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters") if print_info else None
    print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters") if print_info else None
    # Create AdamW optimizer and use the fused version if it is available
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == 'cuda'
    extra_args = dict(fused=True) if use_fused else dict()
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    print(f"using fused AdamW: {use_fused}") if print_info else None

    return optimizer