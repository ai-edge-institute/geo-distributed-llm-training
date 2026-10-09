import argparse
import os
import time
import copy
import gc
from contextlib import nullcontext
import logging
from tqdm import tqdm
import threading

from client.utils.ravan_integration import (
    create_ravan_config, 
    apply_ravan_to_model,
    print_ravan_parameters, 
    validate_ravan_setup,
    get_ravan_state_dict,
    load_ravan_state_dict,
    debug_ravan_parameters,
    ensure_ravan_on_device,
    get_gpt2_target_modules
)

from client.utils.utils import (
    print_color,
    CheckpointManager,
)

from client.utils.training_utils import (
    initialize_model,
    print_layer_params,
    configure_optimizers,
    seed_everything,
    calculate_adaptation_parameters,
    calculate_test_accuracy, 
    log_epoch_metrics,
    set_requires_grad,
    qa_span_metrics,
)

from client.utils.IterableTextDataset import IterableTextDataset

import torch
from torch.utils.data import DataLoader
from client.model.gpt2 import CausalSelfAttention, MLP

import torch.distributed as dist
import torch.cuda.nccl as nccl

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from client.parameter_client import ParameterClient
from client.utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies
from client.utils.training_utils import get_lr, setup_distributed_training

from peft import LoraConfig, get_peft_model

from client.utils.config import TrainingConfig, FineTuningTask, RANDOM_SEED, HybridLoraConfig
from client.utils.metric_utils import FluxdbExporter

from pydantic import Field
from pydantic_settings import BaseSettings


def init_dataloader(config: TrainingConfig, base_seed, rpc_worker_rank, rpc_num_workers, logger, dataloader_workers=8):
    """Initialize data loaders for training and validation."""
    if config.task == FineTuningTask.TEXT_GENERATION:
        data_dir = os.path.join("client/data", config.dataset)
        train_file_path = os.path.join(data_dir, "train.bin")
        val_file_path = os.path.join(data_dir, "val.bin")

        rank = rpc_worker_rank
        world_size = rpc_num_workers

        # Create datasets
        train_dataset = IterableTextDataset(
            train_file_path,
            config.model.block_size,
            "train",
            shuffle=True,
            base_seed=base_seed,
            rank=rank,
            world_size=world_size,
            logger=logger,
        )
        val_dataset = IterableTextDataset(
            val_file_path,
            config.model.block_size,
            "val",
            rank=rank,
            world_size=world_size,
            logger=logger,
        )
    elif config.task == FineTuningTask.QUESTION_ANSWERING:
        data_dir = os.path.join("client/data", config.dataset)
        train_file_path = os.path.join(data_dir, f"train_{config.model.name}.bin")
        val_file_path = os.path.join(data_dir, f"val_{config.model.name}.bin")

        # Load full datasets
        full_train_dataset = torch.load(train_file_path)
        full_val_dataset = torch.load(val_file_path)
        
        # Debug info
        # print(f"Full train dataset type: {type(full_train_dataset)}")
        # print(f"Full train dataset length: {len(full_train_dataset)}")
        # print(f"Worker rank: {rpc_worker_rank}, World size: {rpc_num_workers}")
        
        # Split dataset between workers
        if rpc_num_workers > 1:
            total_train_samples = len(full_train_dataset)
            total_val_samples = len(full_val_dataset)
            
            train_start_idx = (total_train_samples * rpc_worker_rank) // rpc_num_workers
            train_end_idx = (total_train_samples * (rpc_worker_rank + 1)) // rpc_num_workers
            
            val_start_idx = (total_val_samples * rpc_worker_rank) // rpc_num_workers
            val_end_idx = (total_val_samples * (rpc_worker_rank + 1)) // rpc_num_workers
            
            train_indices = list(range(train_start_idx, train_end_idx))
            val_indices = list(range(val_start_idx, val_end_idx))
            
            train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
            val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)
            
            # print(f"FEDERATED SPLIT - Worker {rpc_worker_rank}:")
            # print(f"Train: [{train_start_idx}:{train_end_idx}] = {len(train_dataset)} samples")
            # print(f"Val: [{val_start_idx}:{val_end_idx}] = {len(val_dataset)} samples")
            
        else:
            # Single worker: use full datasets
            train_dataset = full_train_dataset
            val_dataset = full_val_dataset
            print(f"📊 SINGLE WORKER - Using full datasets:")
            print(f"   Train: {len(train_dataset)} samples")
            print(f"   Val: {len(val_dataset)} samples")
    else:
        raise ValueError(f"Task {config.task} not supported")

    device = config.device
    device_type = "cuda" if "cuda" in device else "cpu"
    
    if device_type == "cuda":
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True if config.task == FineTuningTask.QUESTION_ANSWERING else False,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True if config.task == FineTuningTask.QUESTION_ANSWERING else False,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            shuffle=False,
            persistent_workers=True if dataloader_workers > 0 else False,
        )

    return train_loader, val_loader


def set_fsdp_config(config):
    if config.sharding_strategy == "full_shard":
        model_sharding_strategy = ShardingStrategy.FULL_SHARD
    elif config.sharding_strategy == "no_shard":
        model_sharding_strategy = ShardingStrategy.NO_SHARD
    else:
        raise ValueError("Unknown sharding strategy")

    bf16_ready = bfloat_support()
    if bf16_ready:
        print_color(
            f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP",
            "yellow",
        )
        mp_policy = MixedPrecisionPolicies.bfSixteen
    else:
        print_color(
            f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), falling back to float32",
            "yellow",
        )
        mp_policy = MixedPrecisionPolicies.bfSixteen_working

    wrapping_policy = ModuleWrapPolicy({CausalSelfAttention, MLP})

    return model_sharding_strategy, mp_policy, wrapping_policy


@torch.no_grad()
def estimate_loss(model, eval_iters, config: TrainingConfig, val_dataloader, dist_training, qa_metrics=None):
    """Mean validation loss over eval_iters batches.

    For question answering (single-process path) pass a dict as qa_metrics: it is filled
    with 'f1' and 'exact_match' (percentages) computed on the same batches.
    """
    model.eval()
    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters
    device_type = "cuda" if "cuda" in config.device else "cpu"
    losses = torch.zeros(3).to(config.device)

    if dist_training:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        rank = int(os.environ.get("RANK", -1))
        world_size = int(os.environ.get("WORLD_SIZE", -1))

        assert (
            local_rank != -1 and rank != -1 and world_size != -1
        ), "Rank information not found"

        if rank == 0:
            inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")

        with torch.no_grad():
            for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert device_type == "cuda", "Distributed training should be done on GPU"
                
                X, Y = X.to(config.device, non_blocking=True), Y.to(config.device, non_blocking=True)
                logits, loss = model(X, Y)
                losses[0] += loss.item()
                losses[1] += 1

                if rank == 0:
                    inner_pbar.update(1)

        dist.all_reduce(losses, op=dist.ReduceOp.SUM)
        val_loss = losses[0] / losses[1]
        if rank == 0:
            inner_pbar.close()
            print(f"Validation Loss: {val_loss:.4f}")
    else:
        inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")
        em_sum, f1_sum, n_qa = 0.0, 0.0, 0
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break

                if config.task == FineTuningTask.TEXT_GENERATION:
                    X, Y = batch
                    if device_type == "cuda":
                        X, Y = X.to(config.device, non_blocking=True), Y.to(config.device, non_blocking=True)
                    else:
                        X, Y = X.to(config.device), Y.to(config.device)
                    logits, loss = model(X, Y)
                else:
                    if device_type == 'cuda':
                        batch = {k: v.to(config.device, non_blocking=True) for k, v in batch.items()}
                    else:
                        batch = {k: v.to(config.device) for k, v in batch.items()}
                    outputs = model(**batch)
                    loss = outputs.loss
                    if qa_metrics is not None:
                        b_em, b_f1, b_n = qa_span_metrics(outputs, batch)
                        em_sum += b_em
                        f1_sum += b_f1
                        n_qa += b_n

                losses[0] += loss.item()
                losses[1] += 1
                inner_pbar.update(1)

        val_loss = losses[0] / losses[1]
        inner_pbar.close()
        print(f"Validation Loss: {val_loss:.4f}")
        if qa_metrics is not None and config.task == FineTuningTask.QUESTION_ANSWERING:
            qa_metrics["exact_match"] = 100.0 * em_sum / max(n_qa, 1)
            qa_metrics["f1"] = 100.0 * f1_sum / max(n_qa, 1)

    model.train()
    return val_loss


def create_logger(config: TrainingConfig, dist_local_rank):
    model_name = config.model.name
    log_dir = config.log_dir

    logger = logging.getLogger(f"Training Log")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(
        f"{log_dir}/{model_name}-{dist_local_rank}.log", mode="w"
    )
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def create_gpu_logger(config: TrainingConfig, dist_local_rank):
    model_name = config.model.name
    log_dir = config.log_dir

    logger = logging.getLogger(f"GPU Utilization Log")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(
        f"{log_dir}/{model_name}-gpu_utilization-{dist_local_rank}.log", mode="w"
    )
    formatter = logging.Formatter("%(asctime)s - GPU Utilization: %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def log_gpu_utilization(logger, fstats: FluxdbExporter | None, device_index, interval_sec: float = 1.0):
    while True:
        try:
            gpu_utilization = torch.cuda.utilization(device_index)
            logger.info(f"{gpu_utilization}%")
            if fstats is not None:
                fstats.report_gpu_utilization(gpu_utilization)
        except Exception as e:
            logger.info(f"gpu poll error: {e}")
        time.sleep(interval_sec)


class ProgramArguments(BaseSettings):
    config: str = Field(..., description="Path to the YAML configuration file.")
    rpc_master_addr: str = Field(..., description="Address of the RPC master node (the parameter server)")
    rpc_master_port: int = Field(default=4242, description="Port of the RPC master node (the parameter server).")
    rpc_num_workers: int = Field(default=1, description="Number of workers for training, excluding the parameter server.")
    rpc_worker_rank: int = Field(..., description="Global RPC worker rank relative to the rpc parameter server.")
    restore_from_failure: bool = Field(default=False, description="Attempt to restore the model from the latest state on the parameter server.")
    use_low_precision: bool = Field(default=False, description="Use low precision (BF16) for gradient and parameter communication.")
    save_on_sync: bool = Field(default=False, description="Save a checkpoint at every global synchronization.")
    sync_mode: str = Field(default="async", description="Synchronization mode: 'async' (time-based, the parameter server decides) or 'sync' (step-based, every --sync_interval big steps).")
    sync_interval: int = Field(default=60, description="Big steps between two synchronizations; only used with --sync_mode sync.")
    max_sync_rounds: int = Field(default=-1, description="Stop training after this many synchronization rounds (-1 for unlimited).")


def args_from_model(parser: argparse.ArgumentParser, model: ProgramArguments) -> ProgramArguments:
    fields = model.model_fields
    for name, field in fields.items():
        arguments = {
            "dest": name,
            "help": field.description
        }
        if field.annotation is bool:
            arguments["action"] = "store_true"

        parser.add_argument(f"--{name}", **arguments)

    args = parser.parse_args()
    argument_parser_output = vars(args)
    filtered_arguments = {k: v for k, v in argument_parser_output.items() if v is not None and v != False}
    return ProgramArguments(**filtered_arguments)


def initialize_config():
    parser = argparse.ArgumentParser(description="Train an LLM.")
    args = args_from_model(parser, ProgramArguments)
    config = TrainingConfig.from_yaml(args.config)
    return args, config


def setup_adaptation_method(model, adaptation_method, device, config):
    """
    Set up the adaptation method (LoRA, RAVAN or hybrid LoRA) for the model.
    This handles both text generation and question answering tasks.
    """
    # Determine target modules based on task
    if config.task == FineTuningTask.QUESTION_ANSWERING:
        # GPT2ForQuestionAnswering has transformer layers under 'transformer.h.{layer_num}'
        print_color("📋 Auto-detecting target modules for QA task...", "cyan")
        target_modules = get_gpt2_target_modules(model)
        print_color(f"QnA mode: Targeting {len(target_modules)} modules", "cyan")
        
    else:  # TEXT_GENERATION
        # For your custom GPT model, the structure is different
        target_modules = ['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']
        print_color(f"Text generation mode: Targeting {len(target_modules)} modules", "cyan")
    
    # Apply adaptation method
    if adaptation_method.lower() == 'ravan':
        ravan_config = create_ravan_config(
            rank=8,  # Low-rank dimension
            lora_alpha=32,  # Scaling factor
            lora_dropout=0.1,  # Dropout
            num_heads=4,  # RAVAN-specific: number of heads
            b_var=0.0,  
            r_var=0.02,  
            a_var=0.02,
            init_scheme="random_normal",  # Initialization scheme
            target_modules=target_modules  # Task-specific target modules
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
        
        # Debug RAVAN parameters if needed (comment out in production)
        # debug_ravan_parameters(model)


        
    elif adaptation_method.lower() == 'lora':
        # LoRA Configuration with task-specific modules
        lora_config = LoraConfig(
            r=8,  
            lora_alpha=32, 
            lora_dropout=0.1, 
            target_modules=target_modules,
        )
        
        model = get_peft_model(model, lora_config)
        
        #model.print_trainable_parameters()
        
    elif adaptation_method.lower() == 'hybrid_lora':
        # Hybrid LoRA wraps the model exactly like LoRA; the training loop then
        # alternates between the adapter (LoRA) phase and the backbone (LLM) phase.
        lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=target_modules,
        )

        model = get_peft_model(model, lora_config)

    else:
        raise ValueError(f"Unknown adaptation method: {adaptation_method}")
    
    # Enable QA output layer training for question answering task
    if config.task == FineTuningTask.QUESTION_ANSWERING:
        print_color("Enabling QA output layers for training...", "yellow")
        qa_params_found = False
        
        for name, param in model.named_parameters():
            # GPT2ForQuestionAnswering has 'qa_outputs' layer
            if 'qa_outputs' in name:
                print_color(f"  {name}: requires_grad = {param.requires_grad} -> True", 'green')
                param.requires_grad = True
                qa_params_found = True
        
        if not qa_params_found:
            print_color("Warning: No qa_outputs layer found. Model structure:", "red")
            # Debug: print model structure
            for name, _ in model.named_parameters():
                if 'qa' in name.lower() or 'output' in name.lower():
                    print_color(f"  Found: {name}", "yellow")
    
    return model


def handle_parameter_synchronization(
    model, 
    global_sync_model, 
    parameter_client, 
    adaptation_method, 
    big_steps_since_last_sync, 
    model_version, 
    dist_training,
    device, 
    local_optimizer,
    fstats=None,
):
    """
    Handle parameter synchronization with proper device management.

    When fstats (FluxdbExporter) is given, it records per sync the send time
    (rtt_latest_ms), the time spent waiting for and receiving the PS update
    (idle_latest_ms) and the bytes sent/received.
    """
    raw_model = model.module if dist_training else model

    data_sent = 0.0
    data_received = 0.0
    t_send = time.time()
    
    if adaptation_method.lower() in ('lora', 'hybrid_lora'):
        # Pseudo-gradient synchronization (as on main and vis-hybrid-lora): for every
        # parameter that currently has requires_grad (LoRA: the adapters and the QA head;
        # hybrid LoRA: the parameters of the current phase) send
        #   delta = global_sync_model.param - local.param
        # where global_sync_model is the CPU copy of the state after the last sync. The PS
        # averages the deltas of all workers and applies them to its copy (SGD, lr 1.0),
        # i.e. the new global value is the mean of the workers' local values. Parameters
        # without requires_grad stay local.
        global_params = dict(global_sync_model.named_parameters())
        names, grads = [], []
        for name, param in raw_model.named_parameters():
            if param.requires_grad:
                names.append(name)
                grads.append(
                    global_params[name].data.detach().clone() - param.data.detach().to("cpu")
                )
        data_sent = parameter_client.send_gradients(
            grads, big_steps_since_last_sync, model_version, names=names
        )
        t_recv = time.time()
        updated_params, new_version, data_received = parameter_client.get_updated_parameters()
        t_done = time.time()

        # Copy the synchronized parameters into the local model and into global_sync_model
        synced = set(names)
        for name, param in raw_model.named_parameters():
            if name in synced and name in updated_params:
                param.data.copy_(updated_params[name].to(param.device))
                global_params[name].data.copy_(updated_params[name].to(global_params[name].device))

        model_version = new_version

    elif adaptation_method.lower() == 'ravan':
        print_color("Extracting RAVAN state for synchronization...", "cyan")
        
        # Extract and send RAVAN state
        ravan_state = get_ravan_state_dict(raw_model)
        ravan_state = {k: v.to(device) for k, v in ravan_state.items()}
        
        if not ravan_state:
            print_color("Warning: No RAVAN state extracted!", "red")
            return model_version, local_optimizer
        
        # Send to parameter server
        data_sent = parameter_client.send_ravan_state(
            ravan_state, big_steps_since_last_sync, model_version
        )
        
        # Receive from parameter server  
        t_recv = time.time()
        global_ravan_state, new_version, data_received = parameter_client.get_ravan_update()
        t_done = time.time()
        global_ravan_state = {k: v.to(device) for k, v in global_ravan_state.items()}
        
        # BEST FIX: Sync optimizer state with model before parameter update
        print_color("🔧 Syncing optimizer state with model parameters", "yellow")
        sync_optimizer_with_model_parameters(local_optimizer, raw_model, device)
        
        # Load into model
        load_ravan_state_dict(raw_model, global_ravan_state)
        if dist_training:
            load_ravan_state_dict(global_sync_model, global_ravan_state)
        
        print_color(f"✅ RAVAN state synchronized on {device}", "green")
        
        model_version = new_version
        
    else:
        raise ValueError(f"Unknown adaptation method: {adaptation_method}")
    
    print_color(
        f"Synchronized with parameter server. "
        f"Sent: {data_sent:.2f}MB, Received: {data_received:.2f}MB, "
        f"New version: {model_version}",
        "cyan"
    )

    if fstats is not None:
        fstats.rtt_latest = (t_recv - t_send) * 1000
        fstats.idle_latest = (t_done - t_recv) * 1000
        fstats.rtt_all += fstats.rtt_latest
        fstats.idle_all += fstats.idle_latest
        fstats.rtt_counter += 1
        fstats.data_sent_tot += int(data_sent * 1024 * 1024)
        fstats.data_received_tot += int(data_received * 1024 * 1024)
        fstats.big_steps_latest = 0
        fstats.report()
    
    return model_version, local_optimizer


def sync_optimizer_with_model_parameters(optimizer, model, target_device):
    """
    Comprehensive optimizer device synchronization.
    This ensures ALL optimizer state tensors are on the correct device.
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
                            #print_color(f"    Moved {key} from {value.device} to {target_device}", "blue")
    
    # 3. Double-check for any remaining mismatches
    device_issues = 0
    for param_group in optimizer.param_groups:
        for param in param_group['params']:
            # Check parameter device
            if param.device != target_device:
                #print_color(f"⚠️  Parameter still on wrong device: {param.device}", "red")
                param.data = param.data.to(target_device)
                device_issues += 1
                
            # Check gradient device
            if param.grad is not None and param.grad.device != target_device:
                #print_color(f"⚠️  Gradient still on wrong device: {param.grad.device}", "red")
                param.grad = param.grad.to(target_device)
                device_issues += 1
            
            # Check optimizer state device
            if param in optimizer.state:
                param_state = optimizer.state[param]
                for key, value in param_state.items():
                    if isinstance(value, torch.Tensor) and value.device != target_device:
                        #print_color(f"⚠️  Optimizer state {key} still on wrong device: {value.device}", "red")
                        param_state[key] = value.to(target_device)
                        device_issues += 1
    
    if moved_tensors > 0:
        print_color(f"✅ Moved {moved_tensors} tensors to {target_device}", "green")
    
    if device_issues > 0:
        print_color(f"🔧 Fixed {device_issues} remaining device issues", "yellow")
    else:
        print_color(f"✅ All optimizer state confirmed on {target_device}", "green")


def main():
    """Main training function."""
    args, config = initialize_config()
    print_color(config, "yellow")

    env_epochs = os.getenv("NUM_EPOCHS")
    if env_epochs:
        config.num_epochs = int(env_epochs)
        print_color(f"[override] num_epochs = {config.num_epochs} (via NUM_EPOCHS)", "yellow")

    if os.getenv("ALWAYS_SAVE_CHECKPOINT", "0") == "1":
        setattr(config, "always_save_checkpoint", True)
        print_color("[override] always_save_checkpoint = True", "yellow")

    run_tag = os.getenv("RUN_TAG")
    if run_tag:
        from pathlib import Path
        config.model.out_dir = os.path.join(config.model.out_dir, run_tag)
        Path(config.model.out_dir).mkdir(parents=True, exist_ok=True)
        print_color(f"[override] out_dir = {config.model.out_dir}", "yellow")

    # Check if distributed training is enabled
    dist_training = os.environ.get("RANK", -1) != -1

    # Initial distributed training setup
    dist_rank, dist_local_rank, dist_world_size, device, master_process = (
        setup_distributed_training(config, dist_training)
    )

    # Create the output directory if it does not exist
    os.makedirs(config.model.out_dir, exist_ok=True)

    # Create loggers
    logger = create_logger(config, dist_local_rank)

    # Initialize metrics collection
    fstats: FluxdbExporter | None = None
    if master_process:
        fstats = FluxdbExporter()
        fstats.this_client_id = args.rpc_worker_rank
        fstats.epoch_tot = config.num_epochs
    
    # Start GPU utilization logging thread on each process
    if torch.cuda.is_available():
        gpu_logger = create_gpu_logger(config, dist_rank)
        gpu_logging_thread = threading.Thread(
            target=log_gpu_utilization,
            args=(gpu_logger, fstats if master_process else None, torch.cuda.current_device()),
            daemon=True,
        )
        gpu_logging_thread.start()


    # Initialize parameter client
    parameter_client = ParameterClient(
        args.rpc_master_addr,
        args.rpc_master_port,
        args.rpc_worker_rank,
        use_low_precision=args.use_low_precision,
    )
    parameter_client.connect()

    if args.use_low_precision:
        print_color(
            "Using low precision (BF16) for gradient and parameter communication",
            "yellow",
        )
        logger.info(
            "Using low precision (BF16) for gradient and parameter communication"
        )

    # Model initialization
    seed_everything(
        RANDOM_SEED * args.rpc_worker_rank + dist_rank
    )
    if os.environ.get("GDLT_DETERMINISTIC") == "1":  # equivalence runs only (scripts/dev/equiv)
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "GDLT_DETERMINISTIC=1 needs CUBLAS_WORKSPACE_CONFIG=:4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
        # math SDPA only: the memory-efficient (and flash) attention backward is nondeterministic
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)

    # Initialize DataLoader
    if args.restore_from_failure:
        base_seed = (
            RANDOM_SEED * args.rpc_worker_rank + dist_rank + (int(os.environ["GDLT_SEED"]) if os.environ.get("GDLT_SEED") else int(time.time()) % (2**32 - 1))
        )
    else:
        base_seed = RANDOM_SEED * args.rpc_worker_rank + dist_rank

    train_loader, val_loader = init_dataloader(
    config, base_seed, args.rpc_worker_rank, args.rpc_num_workers, logger
    )

    # Initialize base model
    model, checkpoint = initialize_model(
        config.init_from, config.model, device, training_task=config.task
    )

    raw_model = model.module if dist_training else model
        
    adaptation_method = os.getenv('ADAPTATION_METHOD', 'lora').lower()
    print_color(f"Using adaptation method: {adaptation_method}", "yellow")
    
    # Set up the adaptation method
    model = setup_adaptation_method(model, adaptation_method, device, config)

    param_info = calculate_adaptation_parameters(model, adaptation_method)

    if master_process:
        if args.restore_from_failure:
            latest_state, model_version, data_size = (
                parameter_client.get_latest_model_state()
            )
            print_color(
                f"Retrieved latest model state (version {model_version}, {data_size:.2f} MB) from parameter server"
            )

            model = model.to("cpu")
            model.load_state_dict(latest_state)
            model = model.to(device)
            checkpoint = None

            print_color("Model successfully restored from parameter server state")
        else:
            if args.rpc_worker_rank == 0:
                # Worker 0 sends its model to the parameter server
                data_size = parameter_client.send_initial_model(model)
                model_version = 0
                print_color(
                    f"Sent initial model (version {model_version}, {data_size:.2f} MB) to the parameter server for worker {args.rpc_worker_rank}"
                )
            else:
                # Other workers receive the initial model from the parameter server
                model, model_version, data_size = parameter_client.get_initial_model()
                model = model.to(device)
                print_color(
                    f"Received initial model (version {model_version}, {data_size:.2f} MB) from the parameter server for worker {args.rpc_worker_rank}"
                )

            print_color(
                f"Model initialized and synchronized for worker {args.rpc_worker_rank}"
            )

    # Report number of parameters
    if adaptation_method in ('lora', 'hybrid_lora'):
        model.print_trainable_parameters()
    elif adaptation_method == 'ravan':
        print_ravan_parameters(model)

    # Create a CPU model for global synchronization
    if master_process:
        global_sync_model = copy.deepcopy(model).to("cpu")
        print_layer_params(model, args.rpc_worker_rank, logger)

    # Set up FSDP configuration
    if dist_training:
        model_sharding_strategy, mp_policy, wrapping_policy = set_fsdp_config(config)

    # Wrap model into FSDP container if training distributedly
    if dist_training:
        model = FSDP(
            model,
            sharding_strategy=model_sharding_strategy,
            auto_wrap_policy=wrapping_policy,
            mixed_precision=mp_policy,
            device_id=device,
            sync_module_states=True,
        )

    # Optimizer must be created after the model is wrapped with FSDP
    device_type = "cuda" if "cuda" in device else "cpu"
    if adaptation_method == 'hybrid_lora':
        if dist_training:
            raise NotImplementedError(
                "hybrid_lora toggles requires_grad between parameter groups and has not been "
                "validated with FSDP (torchrun); run it with one process per client"
            )
        # Hybrid LoRA: one optimizer per parameter group. The LoRA phase trains the
        # adapters (and the QA head) with the backbone frozen; the LLM phase trains
        # the backbone with the adapters frozen.
        lora_phase_iters = (
            config.hybrid_lora.lora_phase_iters
            if config.hybrid_lora is not None
            else HybridLoraConfig().lora_phase_iters
        )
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
        local_optimizer = lora_optimizer
        hybrid_phase_iter = 0  # big steps since the last PS sync
        print_color(
            f"Hybrid LoRA: {lora_phase_iters} big steps of LoRA phase after every sync, then LLM phase",
            "yellow",
        )
    else:
        local_optimizer = configure_optimizers(
            model,
            config.weight_decay,
            config.learning_rate,
            (config.beta1, config.beta2),
            device_type,
            print_info=True,
        )
    
    if checkpoint is not None:
        local_optimizer.load_state_dict(checkpoint["optimizer"])
    checkpoint = None  # Free up memory
    
    # Initialize checkpoint managers
    checkpoint_manager = CheckpointManager(
        out_dir=config.model.out_dir, max_checkpoints=config.max_checkpoints
    )
    sync_checkpoint_manager = CheckpointManager(
        out_dir=config.model.out_dir, max_checkpoints=1000000
    )

    # Train-loss print interval: log_interval when set in the YAML, else 50 (as before)
    loss_print_interval = (
        config.log_interval if "log_interval" in config.model_fields_set else 50
    )

    # Training loop initialization
    t0 = time.time()
    iter_num = 0
    best_val_loss = 1e9
    big_steps_since_last_sync = 0

    # Calculate gradient accumulation steps
    assert (
        config.equivalent_batch_size % (config.batch_size * dist_world_size) == 0
    ), "Equivalent batch size must be divisible by the product of batch size and world size"
    
    config.gradient_accumulation_steps = config.equivalent_batch_size // (
        config.batch_size * dist_world_size
    )
    
    if master_process:
        print_color(
            f"Gradient accumulation steps: {config.gradient_accumulation_steps}",
            "red",
        )
        logger.info(
            f"Gradient accumulation steps: {config.gradient_accumulation_steps}"
        )

    # Save initial checkpoint if requested
    if args.save_on_sync and master_process:
        checkpoint = {
            "model": global_sync_model.state_dict(),
            "optimizer": local_optimizer.state_dict(),
            "model_args": config.model.model_dump(),
            "iter_num": 0,
            "best_val_loss": 1e9,
            "config": config,
        }
        sync_checkpoint_name = f"sync-model_version-{model_version}-iter-{0}-epoch-{0}.pt"
        sync_checkpoint_manager.save_checkpoint(
            checkpoint, sync_checkpoint_name, is_best=False
        )

    model.train()
    local_optimizer.zero_grad(set_to_none=True)
    print_color("Starting training...", "yellow")
    
    # Synchronization rounds completed (for --max_sync_rounds)
    sync_round_count = 0

    # Main training loop
    for epoch in range(config.num_epochs):
        # Terminate training once the maximum number of sync rounds is reached
        if args.max_sync_rounds >= 0 and sync_round_count >= args.max_sync_rounds:
            break

        if master_process and fstats:
            fstats.epoch_curr = epoch
            fstats.step_tot = int(len(train_loader))

        logger.info(f"epoch {epoch:05d} | num_steps_per_epoch {len(train_loader)}")
        
        for batch in train_loader:
            if master_process and fstats:
                fstats.step_curr = iter_num
            if iter_num == 0:
                very_first_iter_start_time_ms = (time.time() - t0) * 1000
                print_color(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms",
                    "yellow",
                )
                logger.info(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms"
                )

            # Prepare batch data
            if config.task == FineTuningTask.TEXT_GENERATION:
                X, Y = batch
                if device_type == "cuda":
                    X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
                else:
                    X, Y = X.to(device), Y.to(device)
            elif config.task == FineTuningTask.QUESTION_ANSWERING:
                if device_type == 'cuda':
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                else:
                    batch = {k: v.to(device) for k, v in batch.items()}
            else:
                raise ValueError("Unknown task")

            # Hybrid LoRA: pick the phase at the start of every big step
            if adaptation_method == 'hybrid_lora' and iter_num % config.gradient_accumulation_steps == 0:
                if hybrid_phase_iter == 0:
                    set_requires_grad(model, lora=True, llm=False)
                    local_optimizer = lora_optimizer
                    if master_process:
                        print_color(f"Hybrid LoRA phase: lora (adapters train, backbone frozen) at iter {iter_num}", "cyan")
                        logger.info(f"Hybrid LoRA phase: lora at iter {iter_num}")
                elif hybrid_phase_iter == lora_phase_iters:
                    set_requires_grad(model, lora=False, llm=True)
                    local_optimizer = llm_optimizer
                    if master_process:
                        print_color(f"Hybrid LoRA phase: llm (backbone trains, adapters frozen) at iter {iter_num}", "cyan")
                        logger.info(f"Hybrid LoRA phase: llm at iter {iter_num}")

            # Set learning rate for this iteration
            lr = (
                get_lr(
                    iter_num,
                    config.warmup_iters,
                    config.learning_rate,
                    config.lr_decay_iters,
                    config.min_lr,
                )
                if config.decay_lr
                else config.learning_rate
            )
            for param_group in local_optimizer.param_groups:
                param_group["lr"] = lr

            if master_process and fstats:
                fstats.lr_curr = lr

            # Evaluate loss and save checkpoints
            if (iter_num + 1) % config.eval_interval == 0:
                qa_metrics = {} if config.task == FineTuningTask.QUESTION_ANSWERING else None
                val_loss = estimate_loss(
                    model, config.eval_iters, config, val_loader, dist_training,
                    qa_metrics=qa_metrics,
                )
                if qa_metrics and master_process:
                    for line in (
                        f"epoch {epoch:05d} | step {iter_num:010d} | val loss {val_loss:.4f}",
                        f"epoch {epoch:05d} | step {iter_num:010d} | val f1 {qa_metrics['f1']:.2f}",
                        f"epoch {epoch:05d} | step {iter_num:010d} | val em {qa_metrics['exact_match']:.2f}",
                    ):
                        print(line)
                        logger.info(line)
                if fstats:
                    fstats.loss_eval = val_loss.item()
                    if qa_metrics:
                        fstats.f1_val = qa_metrics["f1"]
                        fstats.em_val = qa_metrics["exact_match"]
                    fstats.report()
                test_accuracy_info = calculate_test_accuracy(model, val_loader, config, device)
                
                if master_process:
                    # Get current training loss safely
                    current_train_loss = lossf if 'lossf' in locals() else 0.0
                    log_epoch_metrics(
                        epoch, 
                        current_train_loss, 
                        val_loss, 
                        test_accuracy_info['test_accuracy'], 
                        param_info, 
                        None    
                    )

                is_best = val_loss < best_val_loss
                if is_best or config.always_save_checkpoint:
                    if is_best:
                        best_val_loss = val_loss
                    
                    if iter_num > 0:
                        # Save checkpoint logic
                        if dist_training:
                            save_policy = FullStateDictConfig(
                                offload_to_cpu=True, rank0_only=True
                            )
                            with FSDP.state_dict_type(
                                model, StateDictType.FULL_STATE_DICT, save_policy
                            ):
                                cpu_state = model.state_dict()

                            if master_process:
                                checkpoint = {
                                    "model": cpu_state,
                                    "optimizer": local_optimizer.state_dict(),
                                    "model_args": config.model.model_dump(),
                                    "iter_num": iter_num,
                                    "best_val_loss": best_val_loss,
                                    "config": config,
                                }
                                curr_epoch = f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                        else:
                            checkpoint = {
                                "model": (model.module if dist_training else model).state_dict(),
                                "optimizer": local_optimizer.state_dict(),
                                "model_args": config.model.model_dump(),
                                "iter_num": iter_num,
                                "best_val_loss": best_val_loss,
                                "config": config,
                            }
                            curr_epoch = f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"

                        # Save the checkpoint
                        if master_process:
                            if is_best:
                                best_checkpoint_name = f"best-{curr_epoch}"
                                print(f"Saving best checkpoint to {config.model.out_dir}")
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, best_checkpoint_name, is_best=True
                                )
                            else:
                                print(f"Saving checkpoint to {config.model.out_dir}")
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, curr_epoch, is_best=False
                                )

            if iter_num == 1 and config.eval_only:
                break

            # Forward pass and loss computation
            if dist_training:
                with (
                    model.no_sync()
                    if (iter_num + 1) % config.gradient_accumulation_steps != 0
                    else nullcontext()
                ):
                    _, loss = model(X, Y)
                    loss = loss / config.gradient_accumulation_steps
                    loss.backward()
            else:
                if config.task == FineTuningTask.TEXT_GENERATION:
                    _, loss = model(X, Y)
                elif config.task == FineTuningTask.QUESTION_ANSWERING:
                    outputs = model(**batch)
                    loss = outputs.loss
                else:
                    raise ValueError("Unknown task")
                loss.backward()

            # Optimizer step and parameter synchronization
            if (iter_num + 1) % config.gradient_accumulation_steps == 0:
                big_steps_since_last_sync += 1

                # Clip gradients if necessary
                if config.grad_clip != 0.0:
                    if dist_training:
                        model.clip_grad_norm_(config.grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                
                local_optimizer.step()
                local_optimizer.zero_grad(set_to_none=True)
                if adaptation_method == 'hybrid_lora':
                    hybrid_phase_iter += 1
                if master_process and fstats:
                    fstats.big_steps_latest += 1
                    fstats.big_steps_all += 1

                # Check if it's time to sync with the parameter server
                should_sync = False
                if args.sync_mode == "async":
                    if master_process:
                        should_sync = parameter_client.check_sync_status()

                    if dist_training:
                        # Broadcast the sync status to all processes
                        should_sync_tensor = torch.tensor(
                            [should_sync], dtype=torch.bool, device=device
                        )
                        dist.broadcast(should_sync_tensor, src=0)
                        should_sync = should_sync_tensor.item()
                elif args.sync_mode == "sync":
                    # Step-based: every rank syncs after the same number of big steps
                    local_ready = big_steps_since_last_sync >= args.sync_interval
                    if dist_training:
                        ready_tensor = torch.tensor(
                            [int(local_ready)], dtype=torch.int, device=device
                        )
                        dist.all_reduce(ready_tensor, op=dist.ReduceOp.MIN)
                        should_sync = bool(ready_tensor.item())
                    else:
                        should_sync = local_ready
                else:
                    raise ValueError(f"Unknown sync_mode: {args.sync_mode}")

                if should_sync:
                    if args.sync_mode == "sync" and master_process:
                        print_color(f"Global sync at iter {iter_num}", "cyan")
                        logger.info(f"Global sync at iter {iter_num}")
                    # Handle parameter synchronization
                    try:
                        model_version, local_optimizer = handle_parameter_synchronization(
                            model,
                            global_sync_model,
                            parameter_client,
                            adaptation_method,
                            big_steps_since_last_sync,
                            model_version,
                            dist_training,
                            device,
                            local_optimizer,
                            fstats=fstats if master_process else None,
                        )
                        
                        # Reset counter
                        big_steps_since_last_sync = 0
                        if adaptation_method == 'hybrid_lora':
                            # A new LoRA phase starts after every PS sync
                            hybrid_phase_iter = 0
                        
                    except Exception as e:
                        print_color(f"Parameter synchronization failed: {e}", "red")
                        logger.error(f"Parameter synchronization failed: {e}")
                        # Continue training without sync for this iteration
                        print_color("Continuing training without sync...", "yellow")

                    # Save sync checkpoint if requested
                    if args.save_on_sync and master_process:
                        print_color(
                            f"Saving checkpoint at global sync (iter {iter_num})",
                            "cyan",
                        )
                        logger.info(
                            f"Saving checkpoint at global sync (iter {iter_num})"
                        )

                        checkpoint = {
                            "model": (
                                global_sync_model.state_dict()
                                if dist_training
                                else model.state_dict()
                            ),
                            "optimizer": local_optimizer.state_dict(),
                            "model_args": config.model.model_dump(),
                            "iter_num": iter_num,
                            "best_val_loss": best_val_loss,
                            "config": config,
                        }

                        sync_checkpoint_name = f"sync-model_version-{model_version}-iter-{iter_num}-epoch-{epoch}.pt"
                        sync_checkpoint_manager.save_checkpoint(
                            checkpoint, sync_checkpoint_name, is_best=False
                        )

                    # Count the round and stop once --max_sync_rounds is reached
                    sync_round_count += 1
                    if args.max_sync_rounds >= 0 and sync_round_count >= args.max_sync_rounds:
                        if master_process:
                            print_color(
                                f"Reached max_sync_rounds={args.max_sync_rounds} at iter {iter_num}, stopping",
                                "yellow",
                            )
                            logger.info(
                                f"Reached max_sync_rounds={args.max_sync_rounds} at iter {iter_num}, stopping"
                            )
                        break

            # Timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            
            # Train-loss line every `log_interval` iterations when the YAML sets it,
            # otherwise every 50 (the previous fixed interval). The metrics report keeps
            # its (iter_num + 1) % log_interval schedule.
            print_now = master_process and iter_num % loss_print_interval == 0
            report_now = master_process and (iter_num + 1) % config.log_interval == 0
            if print_now or report_now:
                if dist_training:
                    lossf = loss.item()
                    lossf *= config.gradient_accumulation_steps
                else:
                    lossf = loss

                if print_now:
                    print(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| loss {lossf:.4f} "
                        f"| time {dt * 1000:.2f}ms "
                    )
                    logger.info(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| loss {lossf:.4f} "
                        f"| time {dt * 1000:.2f}ms "
                    )
                if report_now and fstats:
                    fstats.loss_train = lossf
                    fstats.time_train_ms = dt * 1000
                    fstats.report()

            
            iter_num += 1

    # Clean up
    if master_process:
        parameter_client.close()
    if master_process and fstats:
        fstats.close()

    # Sleep to ensure all metrics are exported
    time.sleep(5)


if __name__ == "__main__":
    main()