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

from client.utils.utils import load_yaml_config, update_default_configs, print_color, CheckpointManager

from client.utils.training_utils import DEFAULT_CONFIG, GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS, RANDOM_SEED, initialize_model, print_layer_params, configure_optimizers, seed_everything

import torch
import torch.cuda.amp as amp

from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.utils.data.distributed import DistributedSampler

from client.model.gpt2 import GPT
from client.model.gpt2 import GPTConfig as ModelConfig
from client.model.gpt2 import CausalSelfAttention, MLP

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
from client.utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies

import grpc
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

class IterableTextDataset(IterableDataset):
    def __init__(self, file_path, block_size, dataset_description, logger, shuffle=False, base_seed=0, rank=-1, world_size=-1):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')
        self.shuffle = shuffle
        self.base_seed = base_seed
        self.rng = np.random.default_rng(self.base_seed)
        self.rank = rank
        self.world_size = world_size
        self.dataset_description = dataset_description
        self.logger = logger

        start_idx = 0
        end_idx = len(self.data) - self.block_size
        if self.rank != -1 and self.world_size != -1:
            # This is a distributed training case. We need to split the data among the workers
            total_length = len(self.data) - self.block_size
            per_rank = total_length // self.world_size
            start_idx = self.rank * per_rank
            end_idx = start_idx + per_rank if self.rank != self.world_size - 1 else total_length

            self.data = self.data[start_idx:end_idx + self.block_size]

        print(f"Dataset: {self.dataset_description} | Rank {self.rank}: Base seed: {self.base_seed}")
        self.logger.info(f"Dataset: {self.dataset_description} | Rank {self.rank}: Base seed: {self.base_seed}")

        self.data_len = len(self.data) - self.block_size
        print(f"Dataset: {self.dataset_description} | Rank {self.rank}: Data length: {self.data_len} from {start_idx} to {end_idx-1}" if self.rank != -1 else f"Main process: Data length: {self.data_len} from {start_idx} to {end_idx-1}")
        self.logger.info(f"Dataset: {self.dataset_description} | Rank {self.rank}: Data length: {self.data_len} from {start_idx} to {end_idx-1}" if self.rank != -1 else f"Main process: Data length: {self.data_len} from {start_idx} to {end_idx-1}")

        if self.shuffle:
            print_color(f"Dataset: {self.dataset_description} | Shuffling enabled for rank {self.rank}", color='yellow')
            self.logger.info(f"Dataset: {self.dataset_description} | Shuffling enabled for rank {self.rank}")
            
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # single-process data loading
            start, end = 0, self.data_len
        else:  # in a worker process
            per_worker = int(math.ceil(self.data_len / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, self.data_len)

        self.logger.info(f"Dataset: {self.dataset_description} | Worker {worker_id if worker_info else 'main'} on rank {self.rank} loading data from {start} to {end-1}")

        # Use a generator for indices instead of a list
        def index_generator():
            indices = np.arange(start, end)
            if self.shuffle:
                start_time = time.time()
                self.rng.shuffle(indices)
                end_time = time.time()
                self.logger.info(f"Dataset: {self.dataset_description} | Time taken to shuffle for worker {worker_id} on rank {self.rank}: {end_time - start_time}")
            for idx in indices:
                yield idx

        indices = index_generator()

        for idx in indices:
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y

    def __len__(self):
        return self.data_len

def init_dataloader(config, base_seed, rpc_worker_rank, logger, dataloader_workers=8):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    data_dir = os.path.join('client/data', config['dataset'])
    train_file_path = os.path.join(data_dir, 'train.bin')
    val_file_path = os.path.join(data_dir, 'val.bin')

    rank = int(os.environ.get('RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', -1))

    # Create datasets
    train_dataset = IterableTextDataset(train_file_path, config['block_size'], "train", shuffle=True, base_seed=base_seed, rank=rank, world_size=world_size, logger=logger)
    val_dataset = IterableTextDataset(val_file_path, config['block_size'], "val", rank=rank, world_size=world_size, logger=logger)


    # Create data loaders
    device = config['device']
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    if device_type == 'cuda':
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                                pin_memory=True, num_workers=dataloader_workers, persistent_workers=True if dataloader_workers > 0 else False)
        val_loader = DataLoader(val_dataset, batch_size=config['eval_batch_size'], 
                                pin_memory=True, num_workers=dataloader_workers, persistent_workers=True if dataloader_workers > 0 else False)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                                  persistent_workers=True if dataloader_workers > 0 else False)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                                persistent_workers=True if dataloader_workers > 0 else False)

    return train_loader, val_loader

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
    init_process_group(backend=backend)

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

def set_fsdp_config(config):
    # FSDP configuration

    if config['sharding_strategy'] == 'full_shard':
        model_sharding_strategy = ShardingStrategy.FULL_SHARD
    elif config['sharding_strategy'] == 'no_shard':
        model_sharding_strategy = ShardingStrategy.NO_SHARD
    else:
        raise ValueError("Unknown sharding strategy")
    
    mp_policy = None
    warpping_policy = None

    bf16_ready = bfloat_support()
    if bf16_ready:
        print_color(f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP", 'yellow')
    else:
        print(f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), falling back to float32 computation", 'yellow')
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
def estimate_loss(model, eval_iters, config, val_dataloader, dist_training):
    model.eval()

    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters

    device_type = 'cuda' if 'cuda' in config['device'] else 'cpu'
    losses = torch.zeros(3).to(config['device'])

    if dist_training:
        local_rank = int(os.environ.get('LOCAL_RANK', -1))
        rank = int(os.environ.get('RANK', -1))
        world_size = int(os.environ.get('WORLD_SIZE', -1))

        assert local_rank != -1 and rank != -1 and world_size != -1, "Rank information not found"

        if rank == 0:
            inner_pbar = tqdm(
                range(eval_iters), colour="green", desc="Validation Epoch"
            )

        with torch.no_grad():
            for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert device_type == 'cuda', "Distributed training should be done on GPU"
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(config['device'], non_blocking=True), Y.to(config['device'], non_blocking=True)

                logits, loss = model(X, Y)

                losses[0] += loss.item() # summing up batch loss
                losses[1] += 1           # count steps

                if rank == 0:
                    inner_pbar.update(1)
        
        dist.all_reduce(losses, op=dist.ReduceOp.SUM)   # use all_reduce to sum the losses across all processes
        val_loss = losses[0] / losses[1]
        if rank == 0:
            inner_pbar.close()
            print(f"Validation Loss: {val_loss:.4f}")
    else:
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

def create_logger(log_dir, config, dist_local_rank):
    model_name = config['model']

    logger = logging.getLogger(f'Training Log')
    logger.setLevel(logging.INFO)  # Set to INFO to avoid logging debug-level messages
    file_handler = logging.FileHandler(f'{log_dir}/{model_name}-{dist_local_rank}.log', mode='w')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a GPT model.")
    parser.add_argument('--config', type=str, help='Path to the YAML configuration file.')
    parser.add_argument('--rpc_master_addr', type=str, default='localhost', help='Address of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--rpc_worker_rank', type=int, required=True, help='RPC rank of the worker relative to the rpc parameter server. All FSDP workers share the same rpc worker rank. The rank should be an integer between 0 and num_workers-1.')
    parser.add_argument('--restore_from_failure', action='store_true', help='Attempt to restore the model from the latest state on the parameter server.')
    parser.add_argument('--use_low_precision', action='store_true', help='Use low precision (BF16) for gradient and parameter communication.')
    parser.add_argument('--save_on_sync', action='store_true', help='Save a checkpoint at every global synchronization.')
    args = parser.parse_args()

    return args

class ParameterClient:
    def __init__(self, stub, use_low_precision=False):
        self.stub = stub
        self.total_data_sent = 0
        self.total_data_received = 0
        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32

    def send_gradients(self, grads, big_steps, model_version):
        buffer = io.BytesIO()
        torch.save({
            'grads': [g.to(self.dtype) for g in grads],
            'big_steps': big_steps,
            'model_version': model_version
        }, buffer)
        serialized_grads = buffer.getvalue()
        def grad_generator():
            for i in range(0, len(serialized_grads), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.GradientRequest(gradient_chunk=serialized_grads[i:i+GRPC_CHUNK_SIZE])

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveGradients(grad_generator())
                break
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to send gradients after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying
        
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size
        
        return data_size

    def get_updated_parameters(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                    buffer.write(response.parameter_chunk)
                
                buffer.seek(0)
                data = torch.load(buffer)
                
                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size
                
                # Notify the server that parameters were received successfully
                self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                
                # Convert parameters back to float32
                updated_params = {k: v.float() for k, v in data['model_state'].items()}
                
                return updated_params, data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get updated parameters after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying

    def check_sync_status(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                response = self.stub.CheckSyncStatus(parameter_server_pb2.EmptyRequest())
                return response.should_sync
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to check sync status after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying

    def get_latest_model_state(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.GetLatestModelState(parameter_server_pb2.EmptyRequest()):
                    buffer.write(response.state_chunk)
                
                buffer.seek(0)
                state_data = torch.load(buffer)
                
                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size
                
                # Notify the server that the model state was received successfully
                self.stub.NotifyModelStateReceived(parameter_server_pb2.EmptyRequest())
                
                return state_data['model_state'], state_data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get latest model state after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying

    def send_initial_model(self, model):
        buffer = io.BytesIO()
        torch.save(model, buffer)
        serialized_model = buffer.getvalue()

        def model_generator():
            for i in range(0, len(serialized_model), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.ModelRequest(model_chunk=serialized_model[i:i+GRPC_CHUNK_SIZE])

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveInitialModel(model_generator())
                break
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to send initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size
        
        return data_size

    def get_initial_model(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                model_buffer = io.BytesIO()
                for response in self.stub.SendInitialModel(parameter_server_pb2.EmptyRequest()):
                    model_buffer.write(response.model_chunk)
                
                model_buffer.seek(0)
                init_model_data = torch.load(model_buffer)
                model = init_model_data['model']
                model_version = init_model_data['version']
                
                data_size = model_buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size
                
                # Notify the server that the initial model was received successfully
                self.stub.NotifyInitialModelReceived(parameter_server_pb2.EmptyRequest())
                
                return model, model_version, data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(1)  # Wait for 1 second before retrying

def main():
    args = parse_arguments()

    # Start with default config
    config = DEFAULT_CONFIG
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

    # Initial distributed training setup
    dist_training = int(os.environ.get('RANK', -1)) != -1     # check if we are training distributedly
    if dist_training:
        dist_rank, dist_local_rank, dist_world_size, device = initialize_training(config['backend'])
        master_process = dist_rank == 0  # Check if this is the master process
        config["device"] = device   # override the device with the DDP device
    else:
        dist_rank = 0
        master_process = True  # Single process is always the master
        dist_local_rank = 0
        dist_world_size = 1  # World size is 1 for single-process training
        device = config['device']

    # Create the output directory if it does not exist
    os.makedirs(config['out_dir'], exist_ok=True)

    # We get everything about the RPC from the arguments
    rpc_master_addr = args.rpc_master_addr
    rpc_master_port = args.rpc_master_port
    rpc_num_workers = args.rpc_num_workers
    rpc_worker_rank = args.rpc_worker_rank

    # Initialize the RPC
    if master_process:
        print(f"Initializing RPC client at worker rank {rpc_worker_rank}")
        channel = grpc.insecure_channel(f"{rpc_master_addr}:{rpc_master_port}")
        ps_stub = parameter_server_pb2_grpc.ParameterServerStub(channel)
        parameter_client = ParameterClient(ps_stub, use_low_precision=args.use_low_precision)

    # Create logger
    logger = create_logger(config['out_dir'], config, dist_local_rank)


    if args.use_low_precision:
        print_color("Using low precision (BF16) for gradient and parameter communication", 'yellow')
        logger.info("Using low precision (BF16) for gradient and parameter communication")
    # Model initialization
    seed_everything(RANDOM_SEED * rpc_worker_rank + dist_rank)  # Use different seeds for each worker

    # Initialize DataLoader
    if args.restore_from_failure:
        base_seed = RANDOM_SEED * rpc_worker_rank + dist_rank + int(time.time()) % (2**32-1)
    else:
        base_seed = RANDOM_SEED * rpc_worker_rank + dist_rank
    train_loader, val_loader = init_dataloader(config, base_seed, rpc_worker_rank, logger)
    max_iters = len(train_loader) * config['num_epochs']
    # config['lr_decay_iters'] = max_iters  # set the lr decay iters based on the max iters

    model_args = dict(n_layer=config['n_layer'], n_head=config['n_head'], n_embd=config['n_embd'], block_size=config['block_size'],
                      bias=config['bias'], vocab_size=config['vocab_size'], dropout=config['dropout'])
    model, checkpoint = initialize_model(model_args, config['init_from'], config['out_dir'], device)

    # Synchronize initial model parameters on the master process
    if master_process:
        if args.restore_from_failure:
            latest_state, model_version, data_size = parameter_client.get_latest_model_state()
            print_color(f"Retrieved latest model state (version {model_version}, {data_size:.2f} MB) from parameter server")
            
            model = model.to('cpu')
            model.load_state_dict(latest_state)
            model = model.to(device)
            checkpoint = None  # We don't need to load a checkpoint since we got the state from the parameter server
            
            print_color("Model successfully restored from parameter server state")
        else:
            if rpc_worker_rank == 0:
                # Worker 0 sends its model to the parameter server
                data_size = parameter_client.send_initial_model(model)
                model_version = 0
                print_color(f"Sent initial model (version {model_version}, {data_size:.2f} MB) to the parameter server for worker {rpc_worker_rank}")
            else: 
                # Other workers receive the initial model from the parameter server
                model, model_version, data_size = parameter_client.get_initial_model()
                model = model.to(device)
                print_color(f"Received initial model (version {model_version}, {data_size:.2f} MB) from the parameter server for worker {rpc_worker_rank}")

            print_color(f"Model initialized and synchronized for worker {rpc_worker_rank}")

    # report number of parameters
    print_color("number of parameters: %.2fM" % (model.get_num_params()/1e6,))

    # Create a cpu model for global synchronization
    if master_process:
        global_sync_model = copy.deepcopy(model).to('cpu')  # model for parameter server synchronization, placed on CPU
        print_layer_params(model, rpc_worker_rank, logger)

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
                    sync_module_states=True,    # sync module states across workers using parameters on rank 0
                )
        
    # Optimizer must be created after the model is wrapped with FSDP
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), 
                                           device_type, print_info=True)
    if checkpoint is not None:  # if resuming training
        local_optimizer.load_state_dict(checkpoint['optimizer'])
    checkpoint = None # free up memory
    checkpoint_manager = CheckpointManager(out_dir=config['out_dir'], max_checkpoints=config['max_checkpoints'])    # manage regular checkpoints saving
    sync_checkpoint_manager = CheckpointManager(out_dir=config['out_dir'], max_checkpoints=1000000)  # manage sync checkpoints saving

    # Training loop
    t0 = time.time()
    iter_num, running_mfu = 0, -1.0
    best_val_loss = 1e9
    big_steps_since_last_sync = 0
    if checkpoint is not None:
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']
    raw_model = model.module if dist_training else model  # unwrap FSDP wrapper if needed

    # Calculate the gradient accumulation steps
    assert config['equivalent_batch_size'] % (config['batch_size'] * dist_world_size) == 0, "Equivalent batch size must be divisible by the product of batch size and world size"
    config['gradient_accumulation_steps'] = config['equivalent_batch_size'] // (config['batch_size'] * dist_world_size)
    if master_process:
        print_color(f"Gradient accumulation steps: {config['gradient_accumulation_steps']}", 'red')
        logger.info(f"Gradient accumulation steps: {config['gradient_accumulation_steps']}")


    if args.save_on_sync and master_process:
        # We save the beginning model state before starting training
        checkpoint = {
            'model': global_sync_model.state_dict(),
            'optimizer': local_optimizer.state_dict(),
            'model_args': model_args,
            'iter_num': 0,
            'best_val_loss': 1e9,
            'config': config,
        }
        sync_checkpoint_name = f"sync-model_version-{model_version}-iter-{0}-epoch-{0}.pt"
        sync_checkpoint_manager.save_checkpoint(checkpoint, sync_checkpoint_name, is_best=False)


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
                # Print the first 5 values of X and Y after flattening for verifying that each worker is training with different data
                print(f"X: {X.flatten()[:5]}")
                print(f"Y: {Y.flatten()[:5]}")
                logger.info(f"X: {X.flatten()[:5]}")
                logger.info(f"Y: {Y.flatten()[:5]}")
            if device_type == 'cuda':
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
            else:
                X, Y = X.to(device), Y.to(device)
            
            # determine and set the learning rate for this iteration
            lr = get_lr(iter_num, config['warmup_iters'], config['learning_rate'], config['lr_decay_iters'], config['min_lr']) if config['decay_lr'] else config['learning_rate']
            for param_group in local_optimizer.param_groups:
                param_group['lr'] = lr

            # evaluate the loss on train/val sets and write checkpoints
            if (iter_num + 1) % config['eval_interval'] == 0:
                val_loss = estimate_loss(model, config['eval_iters'], config, val_loader, dist_training)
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
                
                is_best = val_loss < best_val_loss
                if is_best or config['always_save_checkpoint']:
                    if is_best:
                        best_val_loss = val_loss    # update the best validation loss on all rank
                    if iter_num > 0:
                        # Save the checkpoint
                        if dist_training:
                            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                            with FSDP.state_dict_type(
                                model, StateDictType.FULL_STATE_DICT, save_policy
                            ):
                                cpu_state = model.state_dict()

                            if master_process:
                                checkpoint = {
                                    'model': cpu_state,
                                    'optimizer': local_optimizer.state_dict(),
                                    'model_args': model_args,
                                    'iter_num': iter_num,
                                    'best_val_loss': best_val_loss,
                                    'config': config,
                                }

                                curr_epoch = (
                                    f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                                )
                        else:
                            checkpoint = {
                                'model': raw_model.state_dict(),
                                'optimizer': local_optimizer.state_dict(),
                                'model_args': model_args,
                                'iter_num': iter_num,
                                'best_val_loss': best_val_loss,
                                'config': config,
                            }

                            curr_epoch = (
                                f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                            )

                        # Save the best checkpoint
                        if is_best and master_process:
                            best_checkpoint_name = f"best-{curr_epoch}"
                            print(f"saving best checkpoint to {config['out_dir']}")
                            checkpoint_manager.save_checkpoint(checkpoint, best_checkpoint_name, is_best=True)
                        elif master_process:
                            print(f"saving checkpoint to {config['out_dir']}")
                            checkpoint_manager.save_checkpoint(checkpoint, curr_epoch, is_best=False)

            if iter_num == 1 and config['eval_only']:
                break

            if dist_training:
                # Perform gradient accumulation steps (if dist training)
                with model.no_sync() if (iter_num + 1) % config['gradient_accumulation_steps'] != 0 else nullcontext():
                    logits, loss = model(X, Y)
                    loss = loss / config['gradient_accumulation_steps'] # scale the loss to account for gradient accumulation
                                                                        # normalize the gradient under the hood
                    loss.backward()
            else:
                _, loss = model(X, Y)
                loss.backward()
            if (iter_num + 1) % config['gradient_accumulation_steps'] == 0:
                big_steps_since_last_sync += 1

                # clip the gradients if necessary
                if config['grad_clip'] != 0.0:
                    if dist_training:
                        model.clip_grad_norm_(config['grad_clip'])
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
                local_optimizer.step()
                # flush the gradients as soon as we can, no need for this memory anymore
                local_optimizer.zero_grad(set_to_none=True)

                # Check if it's time to sync with the parameter server
                should_sync = False
                if master_process:
                    should_sync = parameter_client.check_sync_status()

                if dist_training:
                    # Broadcast the sync status to all processes
                    should_sync_tensor = torch.tensor([should_sync], dtype=torch.bool, device=device)
                    dist.broadcast(should_sync_tensor, src=0)
                    should_sync = should_sync_tensor.item()
                
                if should_sync:
                    if master_process:
                        print_color(f"Global sync at iter {iter_num}", 'cyan')
                        logger.info(f"Global sync at iter {iter_num}")
                    if dist_training:
                        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                        with FSDP.state_dict_type(
                            model, StateDictType.FULL_STATE_DICT, save_policy
                        ):
                            cpu_state = model.state_dict()

                        if master_process:
                            # Set the global_sync_model gradients to be the difference between model and model_copy_copy
                            for (name1, param1), (name2, param2) in zip(global_sync_model.named_parameters(), cpu_state.items()):
                                assert name1 == name2, "Model parameters do not match"
                                # print the device placement of the parameters
                                param1.grad = param1.data.clone().detach() - param2.data.clone().detach().to('cpu') # it seems that when we only have one shard, the `cpu_state` is on GPU, so we need to move it to CPU
                            grads = [param.grad for param in global_sync_model.parameters()]
                            data_sent = parameter_client.send_gradients(grads, big_steps_since_last_sync, model_version)
                            logger.info(f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                                        f"Total data sent: {parameter_client.total_data_sent:.2f} MB")
                            print(f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                                        f"Total data sent: {parameter_client.total_data_sent:.2f} MB")

                            updated_params, new_version, data_received = parameter_client.get_updated_parameters()
                            logger.info(f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                                        f"Total data received: {parameter_client.total_data_received:.2f} MB")
                            print(f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                                        f"Total data received: {parameter_client.total_data_received:.2f} MB")
                            global_sync_model.load_state_dict(updated_params)
                            model_version = new_version
                        
                        # This is a last-ditch effort. We destroy the previous optimizer and FSDP instance, free up memory, and then re-establish the FSDP instance.
                        # TODO: improve it probably with a more efficient way
                        start_time = time.time()
                        # free up memory of the original FSDP model
                        del model   
                        gc.collect()
                        torch.cuda.empty_cache()

                        # re-establish the FSDP model  
                        if master_process:
                            model = copy.deepcopy(global_sync_model).to(device)  # copy the global_sync_model back to the model
                        else:
                            model, _ = initialize_model(model_args, 'scratch', config['out_dir'], device)
                        model = FSDP(
                            model,
                            sharding_strategy=model_sharding_strategy,
                            auto_wrap_policy=wrapping_policy,
                            mixed_precision=mp_policy,
                            device_id=device,
                            sync_module_states=True,    # sync module states across workers using parameters on rank 0
                        )
                        prev_local_optimizer_state = copy.deepcopy(local_optimizer.state_dict())
                        del local_optimizer
                        gc.collect()
                        local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), device_type)
                        local_optimizer.load_state_dict(prev_local_optimizer_state)
                        end_time = time.time()
                        model_loading_time = end_time - start_time
                    else:
                        cpu_state = model.to('cpu').state_dict()  # copy the model state to CPU

                        # Set the global_sync_model gradients to be the difference between global_sync_model and trained_model_state
                        for (name1, param1), (name2, param2) in zip(global_sync_model.named_parameters(), cpu_state.items()):
                            assert name1 == name2, "Model parameters do not match"
                            param1.grad = param1.data.clone().detach() - param2.data.clone().detach()
                        parameter_client.big_steps_since_last_sync = big_steps_since_last_sync
                        grads = [param.grad for param in global_sync_model.parameters()]
                        data_sent = parameter_client.send_gradients(grads, big_steps_since_last_sync, model_version)
                        logger.info(f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                                    f"Total data sent: {parameter_client.total_data_sent:.2f} MB")
                        
                        updated_params, new_version, data_received = parameter_client.get_updated_parameters()
                        logger.info(f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                                    f"Total data received: {parameter_client.total_data_received:.2f} MB")
                        
                        start_time = time.time()
                        model.load_state_dict(updated_params)
                        model.to(device)
                        global_sync_model.load_state_dict(updated_params)
                        model_version = new_version
                        end_time = time.time()
                        model_loading_time = end_time - start_time

                    if master_process:
                        print_color(f"Model parameters after global sync:")
                        print_layer_params(global_sync_model if dist_training else model, rpc_worker_rank, logger)
                        print(f"Time taken to load model parameters: {model_loading_time:.2f} seconds")
                        logger.info(f"Time taken to load model parameters: {model_loading_time:.2f} seconds")
                    big_steps_since_last_sync = 0

                    if args.save_on_sync and master_process:
                        print_color(f"Saving checkpoint at global sync (iter {iter_num})", 'cyan')
                        logger.info(f"Saving checkpoint at global sync (iter {iter_num})")
                        
                        checkpoint = {
                            'model': global_sync_model.state_dict() if dist_training else model.state_dict(),
                            'optimizer': local_optimizer.state_dict(),
                            'model_args': model_args,
                            'iter_num': iter_num,
                            'best_val_loss': best_val_loss,
                            'config': config,
                        }

                        sync_checkpoint_name = f"sync-model_version-{model_version}-iter-{iter_num}-epoch-{epoch}.pt"
                        sync_checkpoint_manager.save_checkpoint(checkpoint, sync_checkpoint_name, is_best=False)
            # timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if (iter_num + 1) % config['log_interval'] == 0 and master_process:
                if dist_training:
                    # get loss as float. note: this is a CPU-GPU sync point
                    # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
                    lossf = loss.item()
                    lossf *= config['gradient_accumulation_steps']  # scale the loss back up for logging
                    if iter_num >= 5: # let the training loop settle a bit
                        mfu = raw_model.estimate_mfu(config['batch_size'], dt)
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
                else:
                    print(loss)
                    if iter_num >= 5: # let the training loop settle a bit
                        mfu = raw_model.estimate_mfu(config['batch_size'], dt)
                        running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
                    print(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| loss {loss:.4f} "
                        f"| time {dt * 1000:.2f}ms "
                        f"| mfu {running_mfu * 100:.2f}%"
                    )
                    logger.info(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| loss {loss:.4f} "
                        f"| time {dt * 1000:.2f}ms "
                        f"| mfu {running_mfu * 100:.2f}%"
                    )
            iter_num += 1

    # Clean up gRPC channel
    if master_process:
        channel.close()

if __name__ == '__main__':
    main()