import torch
import sys
import os
import inspect
sys.path.append('../')
from utils.utils import print_color

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig

from transformers import GPT2ForQuestionAnswering

import random
import numpy as np

# Define a random seed for initializing the model
# Note: The DataLoader will use its own internal random seed
RANDOM_SEED = 4096

GRPC_CHUNK_SIZE = 64 *16* 1024  # 64 KiB, as suggested by https://github.com/grpc/grpc.github.io/issues/371

DEFAULT_CONFIG = {
        "model": "gpt2", # model name, used for logging & get model from HuggingFace
        "task": "text_generation", # task name, currently supports "text_generation" and "question_answering"
        "out_dir": 'out',
        "max_checkpoints": 10, # maximum number of checkpoints to save
        "eval_interval": 1000, 
        "log_interval": 1,
        "eval_iters": 200,   # number of iterations to evaluate for; -1 means all  
                            
        "eval_only": False, # if True, script exits right after the first eval
        "always_save_checkpoint": True, # if True, always save a checkpoint after each eval
        "init_from": 'scratch', # 'scratch' or 'resume' or 'gpt2*'
        # data
        "dataset": 'openwebtext',
        "batch_size": 12,           # XXX: Can we have different batch sizes for different processes?
                                    # if "gradient_accumulation_steps" is set, this is the per-GPU micro-batch size
        "eval_batch_size": 12,     # batch size for validation set; 
                                    # This batch size should be the same across all processes
        "block_size": 1024, # context length
        "vocab_size": None, # DO NOT SET MANUALLY, will be inferred from the dataset
        # model
        "n_layer": 12,
        "n_head": 12,
        "n_embd": 768,
        "dropout": 0.0, # for pretraining 0 is good, for finetuning try 0.1+
        "bias": False,  # do we use bias inside LayerNorm and Linear layers?
        # training
        "num_epochs": 1,    # number of epochs to train for
                            # FIXME: iters. per epoch can be different when batch size is different across processes
        # adamw optimizer
        "learning_rate": 5e-5,  # max learning rate
        "weight_decay": 1e-1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,   # clip gradients at this value, or disable if == 0.0
        # learning rate decay settings
        "decay_lr": True,   # whether to decay the learning rate
        "warmup_iters": 2000,   # how many steps to warm up for

        "lr_decay_iters": None,     # DO NOT SET MANUALLY, will be set automatically;
                                    # should be ~= max_iters per Chinchilla
        "min_lr": 5e-6, # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
        # Federated learning settings
        "global_sync_iters": 5000,  # global synchronization every N iterations
                                    # should be a multiple of gradient_accumulation_steps
                                    
        # system
        "device": 'cuda',   # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks. 
                            # Only use for single GPU training. For multi-GPU training, override with DDP. 
        "dtype": 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16', # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
    }

def seed_everything(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def initialize_model(model_args, init_from, out_dir, device, training_task, model_name, print_info=False):
    if training_task == "text_generation":
        if init_from == 'scratch':
            # Set seeds for reproducibility
            torch.manual_seed(RANDOM_SEED)

            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            if model_args['vocab_size'] is None:
                print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)") if print_info else None
                model_args['vocab_size'] = 50304
            gptconf = ModelConfig(**model_args) # Update the model configuration based on the provided arguments
            model = GPT(gptconf)
        elif init_from == 'resume':
            print_color(f"Resuming training from {out_dir}", 'yellow') if print_info else None
            ckpt_path = os.path.join(out_dir, 'ckpt.pt')
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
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
    elif training_task == "question_answering":
        if init_from == 'scratch':
            # Get the pre-trained model from HuggingFace
            if model_name == "gpt2":
                model = GPT2ForQuestionAnswering.from_pretrained("gpt2")
            else:
                raise ValueError("Unknown model name")
            

            model.to(device)
            return model, None
        elif init_from == "resume":
            # TODO: Implement resume from checkpoint for question answering task
            raise NotImplementedError("Resume from checkpoint is not implemented for question answering task")
        else:
            raise ValueError("Unknown init_from value")
        
    else:
        raise ValueError("Unknown task")

def print_layer_params(model, rpc_worker_rank, logger, layer_idx=1, log_only=False):
    """
    Selects one layer from the model and outputs its parameters. To check if all workers are
    running with the same initialization, we can compare the parameters of the selected layer.

    Parameters:
    model (torch.nn.Module): The deep neural network model.
    rpc_worker_rank (int): The rank of the worker.
    layer_idx (int): Index of the layer to print parameters for.
    log_only (bool): If True, only log the output without printing.
    logger (logging.Logger): Logger object to use for logging.

    Returns:
    dict: Parameters of the selected layer.
    """
    layers = list(model.named_parameters())
    if not layers:
        raise ValueError("The model has no parameters.")
    
    layer_name, params = layers[layer_idx]

    message = f"On worker rpc rank {rpc_worker_rank}: Selected layer {layer_name} - parameters {params}" if rpc_worker_rank is not None else f"On single worker or PS: Selected layer {layer_name} - parameters {params}"

    if log_only:
        logger.info(message)
    else:
        print_color(message)
        logger.info(message)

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
