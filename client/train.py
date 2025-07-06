import argparse
import os
import time
import copy
import gc
from contextlib import nullcontext
import logging
from tqdm import tqdm
import threading
import os
from client.utils.ravan_integration import create_ravan_config, apply_ravan_to_model, print_ravan_parameters, validate_ravan_setup

from client.utils.utils import (
    print_color,
    CheckpointManager,
)

from client.utils.training_utils import (
    initialize_model,
    print_layer_params,
    configure_optimizers,
    seed_everything,
)

from client.utils.IterableTextDataset import IterableTextDataset

import torch

from torch.utils.data import DataLoader

from client.model.gpt2 import CausalSelfAttention, MLP

# Distributed Training Functions
# DistributedDataParallel
import torch.distributed as dist
import torch.cuda.nccl as nccl

# FSDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import (
    ModuleWrapPolicy,
)

from client.parameter_client import ParameterClient
from client.utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies

from client.utils.training_utils import get_lr, setup_distributed_training

from peft import LoraConfig, get_peft_model

from client.utils.config import TrainingConfig, FineTuningTask, RANDOM_SEED

from client.utils.metric_utils import TelemetryExporter

from pydantic import Field
from pydantic_settings import BaseSettings

from opentelemetry import trace


def init_dataloader(config: TrainingConfig, base_seed, rpc_worker_rank, logger, dataloader_workers=8):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    if config.task == FineTuningTask.TEXT_GENERATION:
        data_dir = os.path.join("client/data", config.dataset)
        train_file_path = os.path.join(data_dir, "train.bin")
        val_file_path = os.path.join(data_dir, "val.bin")

        rank = int(os.environ.get("RANK", -1))
        world_size = int(os.environ.get("WORLD_SIZE", -1))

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

        # Create datasets
        train_dataset = torch.load(train_file_path)
        val_dataset = torch.load(val_file_path)
    else:
        raise ValueError(f"Task {config.task} not supported")


    # Create data loaders
    device = config.device
    device_type = "cuda" if "cuda" in device else "cpu"
    if device_type == "cuda":
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            persistent_workers=True if dataloader_workers > 0 else False,
        )

    return train_loader, val_loader


def set_fsdp_config(config):
    # FSDP configuration

    if config.sharding_strategy == "full_shard":
        model_sharding_strategy = ShardingStrategy.FULL_SHARD
    elif config.sharding_strategy == "no_shard":
        model_sharding_strategy = ShardingStrategy.NO_SHARD
    else:
        raise ValueError("Unknown sharding strategy")

    mp_policy = None
    warpping_policy = None

    bf16_ready = bfloat_support()
    if bf16_ready:
        print_color(
            f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP",
            "yellow",
        )
    else:
        print(
            f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), falling back to float32 computation",
            "yellow",
        )
    if bf16_ready:
        # mixed precision training with FSDP
        mp_policy = MixedPrecisionPolicies.bfSixteen
    else:
        # XXX: can be unstable as we calc with fp32 but update with fp16
        mp_policy = MixedPrecisionPolicies.bfSixteen_working

    # wrapping policy
    # TODO: CPU offloading
    wrapping_policy = ModuleWrapPolicy({CausalSelfAttention, MLP})

    return model_sharding_strategy, mp_policy, wrapping_policy


@torch.no_grad()
def estimate_loss(model, eval_iters, config: TrainingConfig, val_dataloader, dist_training):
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
            inner_pbar = tqdm(
                range(eval_iters), colour="green", desc="Validation Epoch"
            )

        with torch.no_grad():
            for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert (
                    device_type == "cuda"
                ), "Distributed training should be done on GPU"
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(config.device, non_blocking=True), Y.to(
                    config.device, non_blocking=True
                )

                logits, loss = model(X, Y)

                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps

                if rank == 0:
                    inner_pbar.update(1)

        dist.all_reduce(
            losses, op=dist.ReduceOp.SUM
        )  # use all_reduce to sum the losses across all processes
        val_loss = losses[0] / losses[1]
        if rank == 0:
            inner_pbar.close()
            print(f"Validation Loss: {val_loss:.4f}")
    else:
        inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break

                if config.task == FineTuningTask.TEXT_GENERATION:
                    X, Y = batch
                    if device_type == "cuda":
                        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                        X, Y = X.to(config.device, non_blocking=True), Y.to(
                            config.device, non_blocking=True
                        )
                    else:
                        X, Y = X.to(config.device), Y.to(config.device)

                    logits, loss = model(X, Y)
                else:
                    if device_type == 'cuda':
                        batch = {k: v.to(config.device, non_blocking=True) for k, v in batch.items()}
                    else:
                        batch = {k: v.to(config['device']) for k, v in batch.items()}

                    outputs = model(**batch)
                    loss = outputs.loss

                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps

                inner_pbar.update(1)

        val_loss = losses[0] / losses[1]
        inner_pbar.close()
        print(f"Validation Loss: {val_loss:.4f}")

    model.train()

    return val_loss


def create_logger(config: TrainingConfig, dist_local_rank):
    model_name = config.model.name
    log_dir = config.log_dir

    logger = logging.getLogger(f"Training Log")
    logger.setLevel(logging.INFO)  # Set to INFO to avoid logging debug-level messages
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

def log_gpu_utilization(logger, otel_gauge, device_index):
    while True:
        gpu_utilization = torch.cuda.utilization(device_index)
        logger.info(f"{gpu_utilization}%")
        otel_gauge.set(gpu_utilization, {"gpu_id": device_index})
        # print(f"GPU Utilization: {gpu_utilization}%")  # Add this line for debugging
        time.sleep(1)

class ProgramArguments(BaseSettings):
    config: str = Field(..., description="Path to the YAML configuration file.")
    rpc_master_addr: str = Field(..., description="Address of the RPC master node (the parameter server)")
    rpc_master_port: int = Field(default=4242, description="Port of the RPC master node (the parameter server).")
    rpc_num_workers: int = Field(default=1, description="Number of workers for training, excluding the parameter server.")
    rpc_worker_rank: int = Field(..., description="Global RPC worker rank relative to the rpc parameter server. All FSDP workers share the same rpc worker rank. The rank should be an integer between 0 and num_workers-1.")
    restore_from_failure: bool = Field(default=False, description="Attempt to restore the model from the latest state on the parameter server.")
    use_low_precision: bool = Field(default=False, description="Use low precision (BF16) for gradient and parameter communication.")
    save_on_sync: bool = Field(default=False, description="Save a checkpoint at every global synchronization.")


def args_from_model(parser: argparse.ArgumentParser, model: ProgramArguments) -> ProgramArguments:
    "Add Pydantic model to an ArgumentParser"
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

def main():
    args, config = initialize_config()

    print_color(config, "yellow")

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
    telemetry_exporter = TelemetryExporter()
    if master_process:
        training_metrics = telemetry_exporter.training_metrics_factory()

    # Access tracer
    tracer = trace.get_tracer("training_client")
    
    # Start GPU utilization logging thread on each process
    if torch.cuda.is_available():
        gpu_metrics = telemetry_exporter.gpu_metrics_factory()
        gpu_logger = create_gpu_logger(config, dist_rank)
        gpu_logging_thread = threading.Thread(
            target=log_gpu_utilization,
            args=(gpu_logger, gpu_metrics.utilization, torch.cuda.current_device()),
            daemon=True
        )
        gpu_logging_thread.start()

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
    )  # Use different seeds for each worker

    # Initialize DataLoader
    if args.restore_from_failure:
        base_seed = (
            RANDOM_SEED * args.rpc_worker_rank + dist_rank + int(time.time()) % (2**32 - 1)
        )
    else:
        base_seed = RANDOM_SEED * args.rpc_worker_rank + dist_rank

    train_loader, val_loader = init_dataloader(
        config, base_seed, args.rpc_worker_rank, logger
    )

    model, checkpoint = initialize_model(config.init_from, config.model, device, training_task=config.task)
        
#####################################################################    
# Adaptive Method Selection - Support both LoRA and RAVAN


    adaptation_method = os.getenv('ADAPTATION_METHOD', 'lora')  # Default to LoRA
    print_color(f"Using adaptation method: {adaptation_method}", "yellow")

    if adaptation_method.lower() == 'ravan':
        # RAVAN Configuration with same hyperparameters as original LoRA
        ravan_config = create_ravan_config(
            rank=8,  # Same as original LoRA r
            lora_alpha=32,  # Same as original LoRA alpha  
            lora_dropout=0.1,  # Same as original LoRA dropout
            num_heads=4,  # RAVAN-specific: number of heads
            b_var=0.0,  # RAVAN-specific: B matrix variance
            r_var=0.02,  # RAVAN-specific: R matrix variance  
            a_var=0.02,  # RAVAN-specific: A matrix variance
            init_scheme="random_normal",  # RAVAN-specific: initialization
            target_modules=['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']
        )
        
        # Apply RAVAN to the model
        model = apply_ravan_to_model(model, ravan_config)
        
        # Validate RAVAN setup
        if not validate_ravan_setup(model):
            raise RuntimeError("RAVAN setup validation failed")
        
        # Print RAVAN parameter information
        print_ravan_parameters(model)
        
    elif adaptation_method.lower() == 'lora':
        # Original LoRA Configuration (keep exactly as before)
        from peft import LoraConfig, get_peft_model
        
        lora_config = LoraConfig(
            r=8,  # Low-rank dimension
            lora_alpha=32,  # Scaling factor
            lora_dropout=0.1,  # Dropout probability
            target_modules=['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'],  # Target layers
        )
        
        # Wrap GPT model with PEFT
        model = get_peft_model(model, lora_config)
        
        # Print trainable parameters for LoRA
        model.print_trainable_parameters()
        
    else:
        raise ValueError(f"Unknown adaptation method: {adaptation_method}")

    # Handle question answering task specifics (same for both methods)
    if config.task == FineTuningTask.QUESTION_ANSWERING:
        for name, param in model.named_parameters():
            if 'qa_output' in name:
                print_color(f"{name}: Before setting requires_grad = {param.requires_grad}", 'yellow')
                param.requires_grad = True  
                print_color(f"{name}: After setting requires_grad = {param.requires_grad}", 'yellow')

#####################################################################

    # Synchronize initial model parameters on the master process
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
            checkpoint = None  # We don't need to load a checkpoint since we got the state from the parameter server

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

    # report number of parameters
    model.print_trainable_parameters()

    # Create a cpu model for global synchronization
    if master_process:
        global_sync_model = copy.deepcopy(model).to(
            "cpu"
        )  # model for parameter server synchronization, placed on CPU
        print_layer_params(model, args.rpc_worker_rank, logger)

    # Set up the configuration for FSDP
    # TODO: support more diverse configurations
    # Including:
    # - Sharding Strategy
    # - Mixed Precision Policy
    # - Wrapping Policy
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
            sync_module_states=True,  # sync module states across workers using parameters on rank 0
        )

    # Optimizer must be created after the model is wrapped with FSDP
    device_type = "cuda" if "cuda" in device else "cpu"
    local_optimizer = configure_optimizers(
        model,
        config.weight_decay,
        config.learning_rate,
        (config.beta1, config.beta2),
        device_type,
        print_info=True,
    )
    if checkpoint is not None:  # if resuming training
        local_optimizer.load_state_dict(checkpoint["optimizer"])
    checkpoint = None  # free up memory
    checkpoint_manager = CheckpointManager(
        out_dir=config.model.out_dir, max_checkpoints=config.max_checkpoints
    )  # manage regular checkpoints saving
    sync_checkpoint_manager = CheckpointManager(
        out_dir=config.model.out_dir, max_checkpoints=1000000
    )  # manage sync checkpoints saving

    # Training loop
    t0 = time.time()
    iter_num = 0
    best_val_loss = 1e9
    big_steps_since_last_sync = 0
    if checkpoint is not None:
        iter_num = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
    raw_model = (
        model.module if dist_training else model
    )  # unwrap FSDP wrapper if needed

    # Calculate the gradient accumulation steps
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

    if args.save_on_sync and master_process:
        # We save the beginning model state before starting training
        checkpoint = {
            "model": global_sync_model.state_dict(),
            "optimizer": local_optimizer.state_dict(),
            "model_args": config.model.model_dump(),
            "iter_num": 0,
            "best_val_loss": 1e9,
            "config": config,
        }
        sync_checkpoint_name = (
            f"sync-model_version-{model_version}-iter-{0}-epoch-{0}.pt"
        )
        sync_checkpoint_manager.save_checkpoint(
            checkpoint, sync_checkpoint_name, is_best=False
        )

    model.train()
    local_optimizer.zero_grad(set_to_none=True)
    print_color("starting training...", "yellow")
    for epoch in range(config.num_epochs):

        if master_process:
            training_metrics.epoch.add(1)
            training_metrics.steps_per_epoch.set(len(train_loader))

        logger.info(f"epoch {epoch:05d} " f"| num_steps_per_epoch {len(train_loader)} ")
        for batch in train_loader:
            if iter_num == 0:
                very_first_iter_start_time_ms = (time.time() - t0) * 1000
                print_color(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms",
                    "yellow",
                )
                logger.info(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms"
                )
                print_color(f"First batch: {batch}", 'yellow')

            if config.task == FineTuningTask.TEXT_GENERATION:
                X, Y = batch
                if device_type == "cuda":
                    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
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

            # determine and set the learning rate for this iteration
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

            if master_process:
                training_metrics.current_learning_rate.set(lr)

            # evaluate the loss on train/val sets and write checkpoints
            if (iter_num + 1) % config.eval_interval == 0:
                val_loss = estimate_loss(
                    model, config.eval_iters, config, val_loader, dist_training
                )
                if master_process:
                    print(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| val loss {val_loss:.4f}"
                    )
                    logger.info(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| val loss {val_loss:.4f}"
                    )

                    # current validation loss
                    training_metrics.current_validation_loss.set(val_loss)

                is_best = val_loss < best_val_loss
                if is_best or config.always_save_checkpoint:
                    if is_best:
                        best_val_loss = (
                            val_loss  # update the best validation loss on all rank
                        )
                    if iter_num > 0:
                        # Save the checkpoint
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

                                curr_epoch = (
                                    f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                                )
                        else:
                            checkpoint = {
                                "model": raw_model.state_dict(),
                                "optimizer": local_optimizer.state_dict(),
                                "model_args": config.model.model_dump(),
                                "iter_num": iter_num,
                                "best_val_loss": best_val_loss,
                                "config": config,
                            }

                            curr_epoch = (
                                f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                            )

                        # Save the best checkpoint
                        if master_process:
                            if is_best:
                                best_checkpoint_name = f"best-{curr_epoch}"
                                print(f"saving best checkpoint to {config.model.out_dir}")
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, best_checkpoint_name, is_best=True
                                )
                            else:
                                print(f"saving checkpoint to {config.model.out_dir}")
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, curr_epoch, is_best=False
                                )

            if iter_num == 1 and config.eval_only:
                break

            if dist_training:
                # Perform gradient accumulation steps (if dist training)
                with (
                    model.no_sync()
                    if (iter_num + 1) % config.gradient_accumulation_steps != 0
                    else nullcontext()
                ):
                    _, loss = model(X, Y)
                    loss = (
                        loss / config.gradient_accumulation_steps
                    )  # scale the loss to account for gradient accumulation
                    # normalize the gradient under the hood
                    loss.backward()
            else:
                if config.task == FineTuningTask.TEXT_GENERATION:
                    _, loss = model(X,Y)
                elif config.task == FineTuningTask.QUESTION_ANSWERING:
                    outputs = model(**batch)
                    loss = outputs.loss
                else:
                    raise ValueError("Unknown task")
                loss.backward()
            if (iter_num + 1) % config.gradient_accumulation_steps == 0:
                big_steps_since_last_sync += 1

                # clip the gradients if necessary
                if config.grad_clip != 0.0:
                    if dist_training:
                        model.clip_grad_norm_(config.grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.grad_clip
                        )
                local_optimizer.step()
                # flush the gradients as soon as we can, no need for this memory anymore
                local_optimizer.zero_grad(set_to_none=True)

                # Check if it's time to sync with the parameter server
                should_sync = False
                if master_process:
                    should_sync = parameter_client.check_sync_status()

                if dist_training:
                    # Broadcast the sync status to all processes
                    should_sync_tensor = torch.tensor(
                        [should_sync], dtype=torch.bool, device=device
                    )
                    dist.broadcast(should_sync_tensor, src=0)
                    should_sync = should_sync_tensor.item()

                if should_sync:
                    if master_process:
                        print_color(f"Global sync at iter {iter_num}", "cyan")
                        logger.info(f"Global sync at iter {iter_num}")
                    if dist_training:
                        save_policy = FullStateDictConfig(
                            offload_to_cpu=True, rank0_only=True
                        )
                        with FSDP.state_dict_type(
                            model, StateDictType.FULL_STATE_DICT, save_policy
                        ):
                            cpu_state = model.state_dict()
                    else:
                        cpu_state = model.to(
                            "cpu"
                        ).state_dict()  # copy the model state to CPU

                    if master_process:
                        # Set the global_sync_model gradients to be the difference between model and model_copy_copy
                        for (name1, param1), (name2, param2) in zip(
                            global_sync_model.named_parameters(), cpu_state.items()
                        ):
                            if param1.requires_grad:
                                assert name1 == name2, "Model parameters do not match"
                                # print the device placement of the parameters
                                param1.grad = param1.data.clone().detach() - param2.data.clone().detach().to(
                                    "cpu"
                                )  # it seems that when we only have one shard, the `cpu_state` is on GPU, so we need to move it to CPU
                        
                        grads = [
                            param.grad for param in global_sync_model.parameters() if param.requires_grad
                        ]

                        round_trip_start_time = time.time()
                        with tracer.start_as_current_span("round_trip_communication"):
                            with tracer.start_as_current_span("send_local_model_to_parameter_server"):
                                data_sent = parameter_client.send_gradients(
                                    grads, big_steps_since_last_sync, model_version
                                )
                            logger.info(
                                f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                                f"Total data sent: {parameter_client.total_data_sent:.2f} MB"
                            )

                            with tracer.start_as_current_span("receive_global_model_from_parameter_server"):
                                updated_params, new_version, data_received = (
                                    parameter_client.get_updated_parameters()
                                )
                            logger.info(
                                f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                                f"Total data received: {parameter_client.total_data_received:.2f} MB"
                            )
                        round_trip_duration = int((time.time() - round_trip_start_time) *1000)
                        training_metrics.round_trip_time.record(round_trip_duration)

                        if dist_training:
                            global_sync_model.load_state_dict(updated_params)
                            model_version = new_version

                    if dist_training:
                        # This is a last-ditch effort. We destroy the previous optimizer and FSDP instance, free up memory, and then re-establish the FSDP instance.
                        # TODO: improve it probably with a more efficient way
                        start_time = time.time()
                        # free up memory of the original FSDP model
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()

                        # re-establish the FSDP model
                        if master_process:
                            model = copy.deepcopy(global_sync_model).to(
                                device
                            )  # copy the global_sync_model back to the model
                        else:
                            model, _ = initialize_model("scratch", config.model, device)
                        model = FSDP(
                            model,
                            sharding_strategy=model_sharding_strategy,
                            auto_wrap_policy=wrapping_policy,
                            mixed_precision=mp_policy,
                            device_id=device,
                            sync_module_states=True,  # sync module states across workers using parameters on rank 0
                        )
                        prev_local_optimizer_state = copy.deepcopy(
                            local_optimizer.state_dict()
                        )
                        del local_optimizer
                        gc.collect()
                        local_optimizer = configure_optimizers(
                            model,
                            config.weight_decay,
                            config.learning_rate,
                            (config.beta1, config.beta2),
                            device_type,
                        )
                        local_optimizer.load_state_dict(prev_local_optimizer_state)
                        end_time = time.time()
                        model_loading_time = end_time - start_time
                    else:
                        start_time = time.time()

                        # Update all parameters with requires_grad=True in the model
                        # Get a dictionary of model parameters
                        model_params = dict(model.named_parameters())
                        for name, param in updated_params.items():
                            # Check if the parameter exists in the model and requires_grad is True
                            if name in model_params and model_params[name].requires_grad:
                                # Ensure tensors are on the same device
                                param = param.to(model_params[name].device)
                                # Copy the parameter data
                                model_params[name].data.copy_(param.data)
                            # else:
                            #     print(f"Skipping parameter: {name} (either not in model or requires_grad=False)")

                        # Move the model to the correct device if not already
                        model.to(device)

                        # Update the global synchronization model if necessary
                        # Assuming you want to update global_sync_model similarly
                        global_sync_model_params = dict(global_sync_model.named_parameters())

                        for name, param in updated_params.items():
                            if name in global_sync_model_params and global_sync_model_params[name].requires_grad:
                                # Ensure tensors are on the same device
                                param = param.to(global_sync_model_params[name].device)
                                # Copy the parameter data
                                global_sync_model_params[name].data.copy_(param.data)
                            # else:
                            #     print(f"Skipping parameter in global_sync_model: {name} (either not in model or requires_grad=False)")
                        
                        # # Update only the LoRA parameters in the model
                        # model_state_dict = model.load_state_dict(updated_params)
                        
                        # for name, param in updated_params.items():
                        #     if 'lora' in name:
                        #         if name in model_state_dict:
                        #             # Ensure tensors are on the same device
                        #             param = param.to(model_state_dict[name].device)
                        #             model_state_dict[name].copy_(param)
                        #         else:
                        #             print(f"Warning: {name} not found in model state_dict.")

                        # model.to(device)
                        # global_sync_model.load_state_dict(updated_params)

                        model_version = new_version
                        end_time = time.time()
                        model_loading_time = end_time - start_time

                    if master_process:
                        print_color(f"Model parameters after global sync:")
                        print_layer_params(
                            global_sync_model if dist_training else model,
                            args.rpc_worker_rank,
                            logger,
                        )
                        print(
                            f"Time taken to load model parameters: {model_loading_time:.2f} seconds"
                        )
                        logger.info(
                            f"Time taken to load model parameters: {model_loading_time:.2f} seconds"
                        )

                    big_steps_since_last_sync = 0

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
            # timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if (iter_num + 1) % config.log_interval == 0 and master_process:
                if dist_training:
                    # get loss as float. note: this is a CPU-GPU sync point
                    # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
                    lossf = loss.item()
                    lossf *= config.gradient_accumulation_steps
                else:
                    lossf = loss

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
                if master_process:
                    training_metrics.current_training_loss.set(lossf)
            iter_num += 1

    # Clean up gRPC client
    if master_process:
        parameter_client.close()

    # Sleep to make sure all metrics are exported and GPU logging thread has time to finish.
    time.sleep(5)


if __name__ == "__main__":
    main()