import argparse
import os
import pickle
import numpy as np
import math
import time
import copy
import gc
from contextlib import nullcontext
import logging
from tqdm import tqdm
import inspect

from utils.utils import load_yaml_config, update_default_configs, print_color, CheckpointManager

from utils.training_utils import RANDOM_SEED, initialize_model, print_layer_params, configure_optimizers

import torch

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig
from model.gpt2 import CausalSelfAttention, MLP

# Distributed Training Functions
# DistributedDataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
import torch.cuda.nccl as nccl
# FSDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import (
    ModuleWrapPolicy,
    transformer_auto_wrap_policy,
    enable_wrap,
    wrap,
)
from utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies

# PyTorch RPC
import torch.distributed.rpc as rpc
from utils.rpc_utils import call_method, remote_method
from parameter_server import ParameterServer, get_parameter_server

class TextDataset(Dataset):
    def __init__(self, file_path, block_size):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Get one block of data
        x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
        y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
        return x, y
    
def init_dataloader(config):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    data_dir = os.path.join('data', config['dataset'])
    train_file_path = os.path.join(data_dir, 'train.bin')
    val_file_path = os.path.join(data_dir, 'val.bin')

    # Create datasets
    train_dataset = TextDataset(train_file_path, config['block_size'])
    val_dataset = TextDataset(val_file_path, config['block_size'])

    # Create data loaders
    device = config['device']
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    if device_type == 'cuda':
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, 
                                pin_memory=True, num_workers=2, persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=config['eval_batch_size'], shuffle=True, 
                                pin_memory=True, num_workers=2, persistent_workers=True)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True,
                                  num_workers=2, persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=True,
                                num_workers=2, persistent_workers=True)

    return train_loader, val_loader
    
def init_rpc_parameter_synchronization(rpc_master_addr, rpc_master_port, rpc_num_workers, rpc_worker_rank):
    # We will use RPC for parameter synchronization

    rpc_world_size = rpc_num_workers + 1  # Number of workers + 1 for the parameter server

    print(f"Initializing RPC for rpc worker {rpc_worker_rank}...")

    rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
        init_method=f"tcp://{rpc_master_addr}:{rpc_master_port}",
    )

    rpc.init_rpc(
        f"worker{rpc_worker_rank}",
        rank=rpc_worker_rank,
        world_size=rpc_world_size,
        rpc_backend_options=rpc_backend_options
    )

    print(f"RPC worker {rpc_worker_rank}: RPC initialized.")

@torch.no_grad()
def estimate_loss(model, eval_iters, config, val_dataloader):
    model.eval()

    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters

    device_type = 'cuda' if 'cuda' in config['device'] else 'cpu'
    losses = torch.zeros(2).to(config['device'])

    inner_pbar = tqdm(
        range(eval_iters), colour="green", desc="Validation Epoch"
    )
    with torch.no_grad():
        for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
            if batch_idx >= eval_iters:
                break

            if device_type == 'cuda':
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(config['device'], non_blocking=True), Y.to(config['device'], non_blocking=True)
            else:
                X, Y = X.to(config['device']), Y.to(config['device'])

            logits, loss = model(X, Y)
            losses[0] += loss.item() # summing up batch loss
            losses[1] += 1           # count steps

            inner_pbar.update(1)
    
    val_loss = losses[0] / losses[1]
    inner_pbar.close()
    print(f"Validation Loss: {val_loss:.4f}")
    
    model.train()

    return val_loss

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

def create_logger(log_dir, config):
    model_name = config['model']

    logger = logging.getLogger(f'Training Log')
    logger.setLevel(logging.INFO)  # Set to INFO to avoid logging debug-level messages
    file_handler = logging.FileHandler(f'{log_dir}/{model_name}.log', mode='w')
    formatter = logging.Formatter('%(message)s')  # Simplified format without time or debug level
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a GPT model.")
    parser.add_argument('--config', type=str, help='Path to the YAML configuration file.')
    parser.add_argument('--rpc_master_addr', type=str, default='localhost', help='Address of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--rpc_worker_rank', type=int, default=1, help='Rank of the worker. Should be from 1 to num_workers.')  # Worker rank should be from 1 to num_workers; 0 is reserved for the PS
    parser.add_argument('--local_rank', type=int, help='Local rank (GPU number) of the process for distributed training. Should be from 0 to num_gpus-1.')
    args = parser.parse_args()

    return args

def print_local_model_info(model):
    rank = int(os.environ.get('RANK', -1))
    for name, param in model.named_parameters():
        # print(f"{rank} - {name} - {param}")
        # print(f"{rank} - {name} - {param.data.shape}")
        # print(f"{rank} - {name} - {param.grad}")
        print(f"{rank} - {name} - {param.data.shape}")

def main():
    args = parse_arguments()

    # Default configuration, generated based on train.py from nanoGPT repo
    # Can be overridden by the YAML configuration
    config = {
        "model": "gpt2", # model name, used for logging
        "out_dir": 'out',
        "max_checkpoints": 10, # maximum number of checkpoints to save
        "eval_interval": 1000,
        "log_interval": 1,
        "eval_iters": 200,   # number of iterations to evaluate for; -1 means all
        "eval_only": False, # if True, script exits right after the first eval
        "always_save_checkpoint": True, # if True, always save a checkpoint after each eval
        "init_from": 'scratch', # 'scratch' or 'resume' or 'gpt2*'
        # wandb logging
        "wandb_log": False, # disabled by default
        "wandb_project": 'owt',
        "wandb_run_name": 'gpt2',   # 'run' + str(time.time())
        # data
        "dataset": 'openwebtext',
        "gradient_accumulation_steps": 20,   # used to simulate larger batch sizes 
                                            # in local device (CPU or GPU)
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
        "learning_rate": 6e-4,  # max learning rate
        "weight_decay": 1e-1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,   # clip gradients at this value, or disable if == 0.0
        # learning rate decay settings
        "decay_lr": True,   # whether to decay the learning rate
        "warmup_iters": 2000,   # how many steps to warm up for
        "lr_decay_iters": None,     # DO NOT SET MANUALLY, will be set automatically;
                                    # should be ~= max_iters per Chinchilla
        "min_lr": 6e-5, # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
        # Federated learning settings
        "global_sync_iters": 5000,  # global synchronization every N iterations
                                    # should be a multiple of gradient_accumulation_steps
        # system
        "device": 'cuda',   # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks. 
                            # Only use for single GPU training. For multi-GPU training, override with DDP. 
        "dtype": 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16', # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
    }

    # Load and merge YAML configuration if provided
    yaml_config = load_yaml_config(args.config)
    config = update_default_configs(config, yaml_config)

    # Attempt to derive vocab_size from the dataset
    data_dir = os.path.join('data', config['dataset'])
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta.get('vocab_size')
        if meta_vocab_size:
            config['vocab_size'] = meta_vocab_size
            print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")

    print_color(config, 'yellow')

    # We get everything from the arguments
    rpc_master_addr = args.rpc_master_addr
    rpc_master_port = args.rpc_master_port
    rpc_num_workers = args.rpc_num_workers
    rpc_worker_rank = args.rpc_worker_rank
    local_rank = args.local_rank


    # Set the training device based on the local rank
    if 'cuda' in config['device']:
        device = f'cuda:{args.local_rank}'
        torch.cuda.set_device(device)
        config['device'] = device
    else:
        # Use CPU for training
        device = config['device']

    # Initialize the RPC communication with the parameter server only on the master process
    init_rpc_parameter_synchronization(rpc_master_addr=rpc_master_addr, rpc_master_port=rpc_master_port, 
                                       rpc_num_workers=rpc_num_workers, rpc_worker_rank=rpc_worker_rank)
    # Get the ParameterServer RRef
    ps_rref = rpc.remote("ps", get_parameter_server, args=(config, args.rpc_num_workers, args.rpc_worker_rank))

    saving_dir = os.path.join(config['out_dir'], f"worker_{rpc_worker_rank}")
    config['out_dir'] = saving_dir
    os.makedirs(config['out_dir'], exist_ok=True)

    # Model initialization
    model_args = dict(n_layer=config['n_layer'], n_head=config['n_head'], n_embd=config['n_embd'], block_size=config['block_size'],
                      bias=config['bias'], vocab_size=config['vocab_size'], dropout=config['dropout'])
    model, checkpoint = initialize_model(model_args, config['init_from'], config['out_dir'], device)

    torch.manual_seed(1024 + rpc_worker_rank)  # Set seed for reproducibility

    # report number of parameters
    print_color("number of parameters: %.2fM" % (model.get_num_params()/1e6,))

    # Create a cpu model for global synchronization
    global_sync_model = copy.deepcopy(model).to('cpu')  # model for parameter server synchronization, placed on CPU
    print_layer_params(model)

    # Enable faster training with mixed precision
    torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn 
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config['dtype']]
    print_color(f"Using {config['dtype']} precision")
    # When training on GPU, use automatic mixed precision (AMP) to speed up training
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # Initialize a GradScaler. If enabled=False scaler is a no-op
    scaler = torch.cuda.amp.GradScaler(enabled=(config['dtype'] == 'float16'))
    
    logger = create_logger(config['out_dir'], config)

    # Initialize DataLoader
    train_loader, val_loader = init_dataloader(config)
    max_iters = len(train_loader) * config['num_epochs']
    config['lr_decay_iters'] = max_iters  # set the lr decay iters based on the max iters
        
    # Create the local/gloabl step optimier 
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), 
                                           device_type, print_info=True)
    if checkpoint is not None:  # if resuming training
        local_optimizer.load_state_dict(checkpoint['optimizer'])
    checkpoint = None # free up memory
    checkpoint_manager = CheckpointManager(out_dir=config['out_dir'], max_checkpoints=config['max_checkpoints'])    # manage checkpoints saving
    global_optimizer = torch.optim.SGD(global_sync_model.parameters(), lr=1.0)  # global optimizer for parameter server synchronization
                                                                                # using SGD with lr=1.0
                                                                                # TODO: support more optimizers
    
    # Training loop
    t0 = time.time()
    iter_num, running_mfu = 0, -1.0
    best_val_loss = 1e9
    if checkpoint is not None:
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']

    model.train()
    local_optimizer.zero_grad(set_to_none=True)
    print_color("starting training...", 'yellow')
    for epoch in range(config['num_epochs']):
        logger.info(
            f"epoch {epoch:05d} "
            f"| num_steps_per_epoch {len(train_loader)} "
            )
        for batch_idx, (X, Y) in enumerate(train_loader):
            if iter_num == 0:
                very_first_iter_start_time_ms = (time.time() - t0) * 1000
                print_color(f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms", 'yellow')
                logger.info(f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms")
            if device_type == 'cuda':
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
            else:
                X, Y = X.to(device), Y.to(device)
            
            # determine and set the learning rate for this iteration
            lr = get_lr(iter_num, config['warmup_iters'], config['learning_rate'], config['lr_decay_iters'], config['min_lr']) if config['decay_lr'] else config['learning_rate']
            for param_group in local_optimizer.param_groups:
                param_group['lr'] = lr

            if iter_num > 0 and iter_num % config['global_sync_iters'] == 0:    # global sync with ps
                print_color(f"Global sync at iter {iter_num}", 'cyan')
                logger.info(f"Global sync at iter {iter_num}")
                trained_model_state = model.to('cpu').state_dict()  # copy the model state to CPU

                global_optimizer.zero_grad()    # zero the gradients of the global optimizer
                # Set the global_sync_model gradients to be the difference between global_sync_model and trained_model_state
                for (name1, param1), (name2, param2) in zip(global_sync_model.named_parameters(), trained_model_state.items()):
                    assert name1 == name2, "Model parameters do not match"
                    param1.grad = param1.data.clone().detach() - param2.data.clone().detach()

                # Get the gradients from the global_sync_model
                grads = [p.grad.clone() for p in global_sync_model.parameters()]

                # Send the gradients to the parameter server and receive the averaged gradients
                avg_grads = rpc.rpc_sync(
                    ps_rref.owner(),
                    ParameterServer.update_and_fetch_model,
                    args=(ps_rref, grads)
                )

                # Update the model with the averaged gradients
                for p, avg_p in zip(global_sync_model.parameters(), avg_grads):
                    p.grad = avg_p.clone()

                # Step the local optimizer
                global_optimizer.step()

                # This is a last-ditch effort. We destroy the previous optimizer and FSDP instance, free up memory, and then re-establish the FSDP instance.
                # free up memory of the original trained GPU model
                del model   
                gc.collect()
                torch.cuda.empty_cache()

                # re-establish the GPU model for training
                model = copy.deepcopy(global_sync_model).to(device)  # copy the global_sync_model back to the model

                # re-establish the local optimizer
                prev_local_optimizer_state = copy.deepcopy(local_optimizer.state_dict())
                del local_optimizer
                gc.collect()
                local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), device_type)
                local_optimizer.load_state_dict(prev_local_optimizer_state)

            # evaluate the loss on train/val sets and write checkpoints
            if iter_num % config['eval_interval'] == 0:
                val_loss = estimate_loss(model, config['eval_iters'], config, val_loader)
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
                
                is_best = val_loss < best_val_loss
                if is_best or config['always_save_checkpoint']:
                    if iter_num > 0:
                        # Save the checkpoint
                        checkpoint = {
                            'model': model.state_dict(),
                            'optimizer': local_optimizer.state_dict(),
                            'model_args': model_args,
                            'iter_num': iter_num,
                            'best_val_loss': best_val_loss,
                            'config': config,
                        }

                        print(f"saving checkpoint to {config['out_dir']}")
                        curr_epoch = (
                            f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                        )
                        checkpoint_manager.save_checkpoint(checkpoint, curr_epoch)

                        # Save the best checkpoint
                        if is_best:
                            best_val_loss = val_loss
                            best_checkpoint_name = f"best-{curr_epoch}"
                            print(f"saving best checkpoint to {config['out_dir']}")
                            checkpoint_manager.save_checkpoint(checkpoint, best_checkpoint_name, is_best=True)

            if iter_num == 0 and config['eval_only']:
                break

            # Perform gradient accumulation steps
            with model.no_sync() if (iter_num + 1) % config['gradient_accumulation_steps'] != 0 else nullcontext():
                with ctx:
                    logits, loss = model(X, Y)
                    loss = loss / config['gradient_accumulation_steps'] # scale the loss to account for gradient accumulation
                                                                        # normalize the gradient under the hood
                # backward pass, with gradient scaling if training in fp16
                scaler.scale(loss).backward()
            if (iter_num + 1) % config['gradient_accumulation_steps'] == 0:
                # clip the gradients if necessary
                if config['grad_clip'] != 0.0:
                    scaler.unscale_(local_optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
                # step the optimizer and scaler if training in fp16
                scaler.step(local_optimizer)
                scaler.update()
                # flush the gradients as soon as we can, no need for this memory anymore
                local_optimizer.zero_grad(set_to_none=True)

            # timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if iter_num % config['log_interval'] == 0:
                # get loss as float. note: this is a CPU-GPU sync point
                # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
                lossf = loss.item()
                lossf *= config['gradient_accumulation_steps']  # scale the loss back up for logging
                if iter_num >= 5: # let the training loop settle a bit
                    mfu = model.estimate_mfu(config['batch_size'], dt)
                    running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
                print(
                    f"epoch {epoch:05d} "
                    f"| step {iter_num:010d} "
                    f"| loss {lossf:.4f} "
                    f"| time {dt * 1000:.2f}ms "
                    f"| mfu {running_mfu * 100:.2f}%"
                )
                logger.info(
                    f"epoch {epoch:05d} "
                    f"| step {iter_num:010d} "
                    f"| loss {lossf:.4f} "
                    f"| time {dt * 1000:.2f}ms "
                    f"| mfu {running_mfu * 100:.2f}%"
                )
            iter_num += 1

    rpc.shutdown()
    

if __name__ == '__main__':
    main()
