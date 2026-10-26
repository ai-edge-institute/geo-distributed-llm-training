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

from client.utils.config import TrainingConfig, ModelConfig, InitFromEnum, ModelTypeEnum, HF_MODEL_IDS, is_llama

import pickle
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


UNWANTED_PREFIX = '_orig_mod.'   # the prefix torch.compile gives the keys of a compiled model's state dict


def load_model_state(model, state_dict, strict=True):
    """Load a checkpoint's model state into ``model``, first renaming the keys that carry the
    ``torch.compile`` prefix ``_orig_mod.`` (in place, as before). Returns what ``load_state_dict`` returns."""
    for k in list(state_dict.keys()):
        if k.startswith(UNWANTED_PREFIX):
            state_dict[k[len(UNWANTED_PREFIX):]] = state_dict.pop(k)
    return model.load_state_dict(state_dict, strict=strict)


CHECKPOINT_FORMAT = 2
"""Version of the checkpoint dict written by ``make_checkpoint``. 2: ``config`` is a plain dict, ``resume_iter``,
``sync``, ``data``, ``optimizer_format`` (and ``hybrid_lora``) are present. Checkpoints without ``format`` were
written before (``config`` is the pickled ``TrainingConfig``; ``load_checkpoint`` still reads them)."""


def make_checkpoint(model_state, optimizer_entries, config: TrainingConfig, iter_num, best_val_loss, *, sync=False,
                    resume_iter=None, data=None):
    """The checkpoint dict the client writes (regular, best and ``--save_on_sync`` checkpoints).

    ``optimizer_entries``: what the task's ``optimizer_checkpoint`` returned (``optimizer``, ``optimizer_format`` and
    task entries such as ``hybrid_lora``). ``model_args`` (the YAML model section) is stored for GPT-2 only in the
    regular and best checkpoints, and for every model in the sync checkpoints (``sync=True``); ``init_from: resume``
    and ``client/sample.py`` read it for GPT-2. ``config`` is the whole ``TrainingConfig`` as a plain dict
    (``client/sample.py`` dispatches on it), so the file loads with ``torch.load(weights_only=True)``.

    Where training continues (``resume_iter``): a regular or best checkpoint is written at the top of iteration
    ``iter_num``, after its evaluation and before its forward pass, so a resumed run starts with ``iter_num`` and does
    not evaluate it again; a sync checkpoint is written after iteration ``iter_num`` was trained and synchronised, so
    a resumed run starts with ``iter_num + 1`` (and evaluates there if the schedule says so); ``resume_iter`` overrides
    it (the sync checkpoint of the initial model resumes at 0). ``data``: the training data stream of the run
    (``client/utils/startup.data_record``), checked by a resume.
    """
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "model": model_state,
        "model_args": (config.model.model_dump(mode="json") if sync or config.model.name == ModelTypeEnum.gpt2
                       else None),
        "iter_num": iter_num,
        "resume_iter": int(resume_iter) if resume_iter is not None else (iter_num + 1 if sync else iter_num),
        "sync": bool(sync),
        "best_val_loss": best_val_loss,
        "config": config.model_dump(mode="json"),
        "data": data,
    }
    checkpoint.update(optimizer_entries)
    return checkpoint


def _legacy_checkpoint_globals():
    """The classes a checkpoint written before format 2 pickled with its ``TrainingConfig`` (the config models, their
    enums, the run paths, ``set`` for pydantic's fields-set): allowed by ``load_checkpoint`` so that those files load
    with ``weights_only=True`` as well (nothing else is unpickled)."""
    from client.utils import config as cfg
    return [cfg.TrainingConfig, cfg.ModelConfig, cfg.AdaptationConfig, cfg.HybridLoraConfig, cfg.RunPaths,
            cfg.InitFromEnum, cfg.TaskTypeEnum, cfg.FinetuneTaskEnum, cfg.AdaptationEnum, cfg.ModelTypeEnum,
            cfg.BackendEnum, set]


def load_checkpoint(path, map_location="cpu", mmap=False):
    """``torch.load`` of a client checkpoint with ``weights_only=True``: tensors, containers and plain values, plus,
    for a file written before checkpoint format 2, the pickled ``TrainingConfig`` of this code's own configuration
    classes (``_legacy_checkpoint_globals``). A file that needs anything else is refused with a ``ValueError`` (it was
    not written by this client, or by a much older one). ``mmap=True`` maps the tensors instead of reading them (the
    resume checks at start-up, before the model is built)."""
    try:
        with torch.serialization.safe_globals(_legacy_checkpoint_globals()):
            try:
                return torch.load(path, map_location=map_location, weights_only=True, mmap=mmap)
            except RuntimeError as e:
                if not mmap or "zipfile" not in str(e):
                    raise
                # a file in torch's legacy (pre-zip) format cannot be memory-mapped
                return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as e:
        reason = str(e).split("WeightsUnpickler error:")[-1].strip().splitlines()[0]
        raise ValueError(f"{path} is not a checkpoint this client can read with weights_only=True ({reason}); "
                         f"checkpoints are loaded without unpickling arbitrary objects") from None


def _llama_from_scratch(model_config: ModelConfig, print_info):
    print_color("Initializing a new model from scratch", 'yellow') if print_info else None
    llama_config = LlamaConfig.from_pretrained(HF_MODEL_IDS[model_config.name])
    print_color(f"Starting to initialize LLaMA model from scratch", 'yellow') if print_info else None
    loading_start_time = time.time()
    model = Llama(llama_config)
    loading_end_time = time.time()
    print_color(f"LLaMA model loaded in {loading_end_time - loading_start_time} seconds", 'yellow')
    return model


def initialize_model(init_from, model_config: ModelConfig, *, crop_to_config, print_info=False, out_dir=None,
                     hf_model_id=None, load_resumed_state=True, map_location="cpu", device=None):
    """The model factory of both tasks: ``(model, checkpoint)``, the checkpoint only for ``init_from: resume``.

    ``init_from``:
      * ``scratch``: GPT-2 from ``model_config`` (vocabulary 50304 when unset), LLaMA from the architecture of
        ``HF_MODEL_IDS[name]`` with random weights;
      * ``resume``: ``<out_dir>/ckpt.pt``; GPT-2 takes its shape from the checkpoint (``gpt_args_from_checkpoint``),
        LLaMA the architecture of its name. ``load_resumed_state=False`` leaves the weights to the caller (the
        finetuning task loads them after wrapping the model in its adapter);
      * ``hf`` (the YAML may say ``gpt2`` or ``pretrain``): the Hugging Face weights, GPT-2 through
        ``GPT.from_pretrained('gpt2')`` (1024 positions, vocabulary 50257, biases), LLaMA through
        ``Llama.from_pretrained(hf_model_id or HF_MODEL_IDS[name])``.

    ``crop_to_config`` is the per-task GPT-2 block-size rule. Pretraining (True) crops the positions of a model
    loaded with the Hugging Face weights down to the YAML ``model.block_size`` when that is smaller; scratch
    models have the YAML size and resumed ones keep their checkpoint's. Finetuning (False) never crops (the
    finetuning lineage compared the configured size with itself), so a model loaded with the GPT-2 weights keeps
    its 1024 positions.

    ``map_location`` is where the resumed checkpoint is loaded; ``device``, if given, is where the model goes.
    """
    model_args = model_config.model_dump()
    checkpoint = None
    if init_from == InitFromEnum.scratch:
        if is_llama(model_config):
            model = _llama_from_scratch(model_config, print_info)
        elif model_config.name == ModelTypeEnum.gpt2:
            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            if model_args['vocab_size'] is None:
                print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)") if print_info else None
                model_args['vocab_size'] = 50304
            gptconf = GPTConfig(**model_args) # Update the model configuration based on the provided arguments
            model = GPT(gptconf)
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
    elif init_from == InitFromEnum.resume:
        if out_dir is None:
            raise ValueError("init_from=resume needs the checkpoint directory (out_dir)")
        if model_config.name == ModelTypeEnum.gpt2:
            print_color(f"Resuming training from {out_dir}", 'yellow')
            ckpt_path = resume_checkpoint_path(out_dir)
            checkpoint = load_checkpoint(ckpt_path, map_location=map_location, mmap=True)
            # force these config attributes to be equal otherwise we can't even resume training
            # the rest of the attributes (e.g. dropout) can stay as desired from command line
            model_args = gpt_args_from_checkpoint(checkpoint, model_args)
            gptconf = GPTConfig(**model_args)
            model = GPT(gptconf)
        elif is_llama(model_config):
            print_color(f"Resuming training from {out_dir}", 'yellow')
            ckpt_path = resume_checkpoint_path(out_dir)
            checkpoint = load_checkpoint(ckpt_path, map_location=map_location, mmap=True)
            model = Llama(LlamaConfig.from_pretrained(HF_MODEL_IDS[model_config.name]))
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
        if load_resumed_state:
            load_model_state(model, checkpoint['model'])
    elif init_from == InitFromEnum.hf:
        if model_config.name == ModelTypeEnum.gpt2:
            print_color(f"Initializing from OpenAI GPT-2 weights: gpt2", 'yellow')
            override_args = dict(dropout=model_args['dropout'])
            model = GPT.from_pretrained("gpt2", override_args)
            # read off the created config params, so we can store them into checkpoint correctly
            for k in GPT_SHAPE_ARGS:
                model_args[k] = getattr(model.config, k)
            if crop_to_config and model_config.block_size < model.config.block_size:
                # crop down the block size (i.e., context length) to the configured one
                model.crop_block_size(model_config.block_size)
        elif is_llama(model_config):
            hf_id = hf_model_id or HF_MODEL_IDS[model_config.name]
            print_color(f"Initializing from Hugging Face weights: {hf_id}", "yellow")
            model = Llama.from_pretrained(hf_id)
        else:
            raise NotImplementedError(f"Unknown model type: {model_config.name}")
    else:
        raise ValueError(f"Unknown value for init_from: {init_from}")
    if device is not None:
        model.to(device)
    return model, checkpoint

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