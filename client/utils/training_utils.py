import torch
import sys
import os
import inspect
import math

sys.path.append('../')
from client.utils.utils import print_color

from client.model.gpt2 import GPT
from client.model.gpt2 import GPTConfig

from client.utils.config import TrainingConfig, ModelConfig, FineTuningTask

from transformers import GPT2ForQuestionAnswering

import random
import numpy as np

def seed_everything(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def initialize_model(init_from, model_config: ModelConfig, device, training_task: FineTuningTask, print_info=False):
    model_args = model_config.model_dump()
    out_dir = model_config.out_dir
    if training_task == FineTuningTask.TEXT_GENERATION:
        if init_from == 'scratch':
            print_color("Initializing a new model from scratch", 'yellow') if print_info else None
            if model_args['vocab_size'] is None:
                print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)") if print_info else None
                model_args['vocab_size'] = 50304
            gptconf = GPTConfig(**model_args) # Update the model configuration based on the provided arguments
            model = GPT(gptconf.model_dump())
        elif init_from == 'resume':
            print_color(f"Resuming training from {out_dir}", 'yellow') if print_info else None
            ckpt_path = os.path.join(out_dir, 'ckpt.pt')
            checkpoint = torch.load(ckpt_path, map_location=device)
            checkpoint_model_args = checkpoint['model_args']
            # force these config attributes to be equal otherwise we can't even resume training
            # the rest of the attributes (e.g. dropout) can stay as desired from command line
            for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
                model_args[k] = checkpoint_model_args[k]
            gptconf = GPTConfig(**model_args)
            model = GPT(gptconf.model_dump())
            state_dict = checkpoint['model']
            # fix the keys of the state dictionary :(
            # honestly no idea how checkpoints sometimes get this prefix, have to debug more
            unwanted_prefix = '_orig_mod.'
            for k, v in list(state_dict.items()):
                if k.startswith(unwanted_prefix):
                    state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            model.load_state_dict(state_dict)
        elif (hasattr(init_from, "value") and init_from.value.startswith('gpt2')) or str(init_from).startswith('gpt2'):
            print_color(f"Initializing from OpenAI GPT-2 weights: {init_from}", 'yellow') if print_info else None
            override_args = dict(dropout=model_args['dropout'])
            model = GPT.from_pretrained(init_from.value, override_args)
            # read off the created config params, so we can store them into checkpoint correctly
            for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
                model_args[k] = model.config[k] if isinstance(model.config, dict) else getattr(model.config, k)
        else:
            raise ValueError("Unknown value for init_from")
        # crop down the bock size (i.e., context length) if necessary
        block_size = model_args['block_size']
        if block_size < model_config.block_size:
            model.crop_block_size(block_size)
            model_args['block_size'] = block_size
        model.to(device)

        return model, checkpoint if init_from == 'resume' else None
    elif training_task == FineTuningTask.QUESTION_ANSWERING:
        if init_from == 'scratch':
            # Get the pre-trained model from HuggingFace
            if model_config.name == "gpt2":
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


def qa_span_metrics(outputs, batch):
    """
    Token-span exact match and F1 for extractive QA (SQuAD-style start/end positions).

    The predicted span is [min(argmax start, argmax end), max(...)]; EM requires both
    boundaries to match the gold span, F1 is the token-overlap F1 between the spans.
    Returns (exact_match_sum, f1_sum, num_examples) for the batch.
    """
    pred_s_raw = outputs.start_logits.argmax(dim=-1)
    pred_e_raw = outputs.end_logits.argmax(dim=-1)
    s = torch.minimum(pred_s_raw, pred_e_raw)
    e = torch.maximum(pred_s_raw, pred_e_raw)

    gold_s = batch["start_positions"]
    gold_e = batch["end_positions"]

    em = ((s == gold_s) & (e == gold_e)).float()

    overlap = (torch.minimum(e, gold_e) - torch.maximum(s, gold_s) + 1).clamp(min=0)
    pred_len = (e - s + 1).clamp(min=1)
    gold_len = (gold_e - gold_s + 1).clamp(min=1)
    prec = overlap / pred_len
    rec = overlap / gold_len
    f1 = (2 * prec * rec) / (prec + rec).clamp(min=1e-8)

    return em.sum().item(), f1.sum().item(), s.size(0)


def calculate_test_accuracy(model, test_dataloader, config, device):
    """Calculate testing accuracy based on task type"""
    model.eval()
    total_samples = 0
    correct_predictions = 0
    total_loss = 0.0
    
    device_type = "cuda" if "cuda" in device else "cpu"
    
    with torch.no_grad():
        for batch in test_dataloader:
            if config.task == FineTuningTask.TEXT_GENERATION:
                X, Y = batch
                if device_type == "cuda":
                    X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
                else:
                    X, Y = X.to(device), Y.to(device)
                
                logits, loss = model(X, Y)
                
                # Next-token prediction accuracy
                predictions = torch.argmax(logits, dim=-1)
                mask = (Y != -100)  # Ignore padding tokens
                correct_predictions += (predictions == Y)[mask].sum().item()
                total_samples += mask.sum().item()
                
            elif config.task == FineTuningTask.QUESTION_ANSWERING:
                if device_type == 'cuda':
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                else:
                    batch = {k: v.to(device) for k, v in batch.items()}
                
                outputs = model(**batch)
                loss = outputs.loss
                
                # Exact match accuracy for QA
                start_logits = outputs.start_logits
                end_logits = outputs.end_logits
                
                start_predictions = torch.argmax(start_logits, dim=-1)
                end_predictions = torch.argmax(end_logits, dim=-1)
                
                start_correct = (start_predictions == batch['start_positions'])
                end_correct = (end_predictions == batch['end_positions'])
                exact_match = (start_correct & end_correct)
                
                correct_predictions += exact_match.sum().item()
                total_samples += batch['input_ids'].size(0)
            
            total_loss += loss.item()
    
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / len(test_dataloader) if len(test_dataloader) > 0 else 0.0
    
    model.train()
    
    return {
        'test_accuracy': accuracy,
        'test_loss': avg_loss,
        'total_samples': total_samples
    }


def log_epoch_metrics(epoch, train_loss, val_loss, test_accuracy, param_info, logger):
    print(
        f"EPOCH {epoch:03d} | "
        f"Train: {train_loss:.4f} | "
        f"Val: {val_loss:.4f} | "
        f"Test Acc: {test_accuracy:.4f} | "
        f"Params: {param_info['trainable_parameters']:,}"
    )