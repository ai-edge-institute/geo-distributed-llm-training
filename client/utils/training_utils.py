import torch
import sys
import os
import inspect
import math

sys.path.append('../')
from client.utils.utils import print_color, LATEST_CHECKPOINT

from transformers import LlamaConfig

from client.model.gpt2 import GPT
from client.model.gpt2 import GPTConfig
from client.model.llama import Llama

from client.utils.config import TrainingConfig, ModelConfig, InitFromEnum, ModelTypeEnum

import random
import numpy as np
import time

def seed_everything(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def seed_term(cli_seed=None):
    """The run-specific term of the per-process seeds (RANDOM_SEED * rpc_worker_rank + dist_rank + term).

    Precedence: --seed (cli_seed) > the GDLT_SEED environment variable > int(time.time()) % (2**32 - 1).
    Without --seed and GDLT_SEED the term is time-based, as before, so two runs never match.
    """
    if cli_seed is not None:
        return int(cli_seed)
    env_seed = os.environ.get("GDLT_SEED")
    if env_seed:
        return int(env_seed)
    return int(time.time()) % (2**32 - 1)

def configure_determinism(enabled=False):
    """Turn on deterministic algorithms when --deterministic is given or GDLT_DETERMINISTIC=1.

    Sets CUBLAS_WORKSPACE_CONFIG=:4096:8 when it is unset or empty (cuBLAS needs it for deterministic
    GEMMs; an explicit value is kept) and calls torch.use_deterministic_algorithms(True, warn_only=True):
    ops without a deterministic kernel warn instead of failing. Returns whether it was enabled.
    """
    if not (enabled or os.environ.get("GDLT_DETERMINISTIC") == "1"):
        return False
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    return True

def resume_checkpoint_path(out_dir):
    """<out_dir>/ckpt.pt, the checkpoint `init_from: resume` loads; a clear error when it is missing."""
    path = os.path.join(out_dir, LATEST_CHECKPOINT)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"init_from: resume needs {path}: the latest regular checkpoint of the run directory, written by a "
            f"run with the same run_name, --runs_root and --rpc_worker_rank")
    return path


GPT_SHAPE_ARGS = ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']


def gpt_args_from_checkpoint(checkpoint, model_args):
    """The GPT-2 arguments to rebuild the model of a checkpoint (init_from: resume).

    The shape arguments come from the checkpoint's model_args (the YAML model section of the run that wrote
    it); vocab_size and block_size are then taken from the embedding tensors, because the YAML often leaves
    vocab_size unset (a scratch model defaults to 50304, the GPT-2 weights have 50257) and a model loaded with
    the GPT-2 weights keeps its 1024 positions. Returns a new dict.
    """
    args = dict(model_args)
    saved = checkpoint.get('model_args') or {}
    for k in GPT_SHAPE_ARGS:
        if saved.get(k) is not None:
            args[k] = saved[k]
    state_dict = checkpoint['model']
    for suffix, field in (('transformer.wte.weight', 'vocab_size'), ('transformer.wpe.weight', 'block_size')):
        shapes = [v.shape[0] for k, v in state_dict.items() if k.endswith(suffix) and torch.is_tensor(v)]
        if shapes:
            args[field] = int(shapes[0])
    return args


def initialize_model(init_from, model_config: ModelConfig, print_info=False, out_dir=None):
    """out_dir: checkpoint directory (TrainingConfig.out_dir); needed for init_from=resume (ckpt.pt)."""
    model_args = model_config.dict()
    if init_from == InitFromEnum.scratch:
        if model_config.name == ModelTypeEnum.gpt2:
            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            if model_args['vocab_size'] is None:
                print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)") if print_info else None
                model_args['vocab_size'] = 50304
            gptconf = GPTConfig(**model_args) # Update the model configuration based on the provided arguments
            model = GPT(gptconf)
        elif model_config.name == ModelTypeEnum.llama_1b:
            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            config = LlamaConfig.from_pretrained("meta-llama/Llama-3.2-1B")
            print_color(f"Starting to initialize LLaMA model from scratch", 'yellow') if print_info else None
            loading_start_time = time.time()
            model = Llama(config)
            loading_end_time = time.time()
            print_color(f"LLaMA model loaded in {loading_end_time - loading_start_time} seconds", 'yellow')
        elif model_config.name == ModelTypeEnum.llama_8b:
            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            config = LlamaConfig.from_pretrained("meta-llama/Llama-3.1-8B")
            print_color(f"Starting to initialize LLaMA model from scratch", 'yellow') if print_info else None
            loading_start_time = time.time()
            model = Llama(config)
            loading_end_time = time.time()
            print_color(f"LLaMA model loaded in {loading_end_time - loading_start_time} seconds", 'yellow')
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
    elif init_from == InitFromEnum.resume:
        if out_dir is None:
            raise ValueError("init_from=resume needs the checkpoint directory (out_dir)")
        if model_config.name == ModelTypeEnum.gpt2:
            print_color(f"Resuming training from {out_dir}", 'yellow')
            ckpt_path = resume_checkpoint_path(out_dir)
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # force these config attributes to be equal otherwise we can't even resume training
            # the rest of the attributes (e.g. dropout) can stay as desired from command line
            model_args = gpt_args_from_checkpoint(checkpoint, model_args)
            gptconf = GPTConfig(**model_args)
            model = GPT(gptconf)
            state_dict = checkpoint['model']
            # fix the keys of the state dictionary :(
            # honestly no idea how checkpoints sometimes get this prefix, have to debug more
            unwanted_prefix = '_orig_mod.'
            for k, v in list(state_dict.items()):
                if k.startswith(unwanted_prefix):
                    state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            model.load_state_dict(state_dict)
        elif model_config.name == ModelTypeEnum.llama_1b or model_config.name == ModelTypeEnum.llama_8b:
            print_color(f"Resuming training from {out_dir}", 'yellow')
            ckpt_path = resume_checkpoint_path(out_dir)
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if model_config.name == ModelTypeEnum.llama_1b:
                config = LlamaConfig.from_pretrained("meta-llama/Llama-3.2-1B")
            elif model_config.name == ModelTypeEnum.llama_8b:
                config = LlamaConfig.from_pretrained("meta-llama/Llama-3.1-8B")
            model = Llama(config)
            model.load_state_dict(checkpoint['model'])
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
    elif init_from == InitFromEnum.pretrain:
        if model_config.name == ModelTypeEnum.gpt2:
            print_color(f"Initializing from OpenAI GPT-2 weights: {init_from}", 'yellow') if print_info else None
            override_args = dict(dropout=model_args['dropout'])
            model = GPT.from_pretrained(init_from, override_args)
            # read off the created config params, so we can store them into checkpoint correctly
            for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
                model_args[k] = getattr(model.config, k)
        elif model_config.name == ModelTypeEnum.llama_1b or model_config.name == ModelTypeEnum.llama_8b:
            print_color(f"Initializing from Meta AI's LLaMA weights: {init_from}", 'yellow') if print_info else None
            # TODO: Implement LLaMA initialization from Meta AI's weights
            raise NotImplementedError(f"LLaMA initialization from Meta AI's weights is not implemented yet")
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
    else:
        raise ValueError("Unknown value for init_from")
    if model_config.name == ModelTypeEnum.gpt2:
        # crop down the bock size (i.e., context length) if necessary
        block_size = model_args['block_size']
        if block_size < model.config.block_size:
            model.crop_block_size(block_size)
            model_args['block_size'] = block_size

    return model, checkpoint if init_from == InitFromEnum.resume else None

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

# learning rate decay scheduler (cosine with warmup), based on nanoGPT
def get_lr(iter_num, warmup_iters, learning_rate, lr_decay_iters, min_lr):
    # 1) linear warmup for warmup_iters steps
    if iter_num < warmup_iters:
        return learning_rate * iter_num / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if iter_num > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (iter_num - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

def setup_distributed_training(config: TrainingConfig, distributed: bool):
    """
    Initializes distributed training setup.
    
    Args:
        config: The configuration object.

    Returns:
        dist_rank: The rank of the process in distributed training.
        dist_local_rank: The local rank of the process.
        dist_world_size: The total number of processes in distributed training.
        device: The device to be used for training.
        master_process: A boolean indicating if this is the master process.
    """
    print(config)
    if distributed:
        dist_rank, dist_local_rank, dist_world_size, device = initialize_training(config.backend)
        master_process = (dist_rank == 0)  # Check if this is the master process
        config.device = device  # Override the device with the DDP device
    else:
        dist_rank = 0
        dist_local_rank = 0
        dist_world_size = 1  # World size is 1 for single-process training
        device = config.device
        master_process = True  # Single process is always the master

    return dist_rank, dist_local_rank, dist_world_size, device, master_process

def initialize_training(backend):
    """
    Initialize the Distributed Data Parallel (DDP) environment.

    Args:
        backend (str): The backend to use for distributed training (e.g., 'nccl', 'gloo').

    Returns:
        tuple: Contains ddp_rank, ddp_local_rank, ddp_world_size, and device information.
            - ddp_rank (int): The global rank of the process.
            - ddp_local_rank (int): The local rank of the process on the node.
            - ddp_world_size (int): The total number of processes.
            - device (str): The CUDA device to be used by this process.
    """
    # Initialize the process group for distributed training
    torch.distributed.init_process_group(backend=backend)

    # Retrieve the unique global rank of the process from the environment variable
    dist_rank = int(os.environ['RANK'])

    # Retrieve the local rank (GPU no. in local node) of the process on the node from the environment variable
    dist_local_rank = int(os.environ['LOCAL_RANK'])

    # Retrieve the total number of processes from the environment variable
    dist_world_size = int(os.environ['WORLD_SIZE'])

    # Determine the CUDA device to be used by this process based on the local rank
    device = f'cuda:{dist_local_rank}'

    # Set the CUDA device for this process
    torch.cuda.set_device(device)

    return dist_rank, dist_local_rank, dist_world_size, device