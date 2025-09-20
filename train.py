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

from utils.training_utils import DEFAULT_CONFIG, GRPC_CHUNK_SIZE, RANDOM_SEED, initialize_model, print_layer_params, configure_optimizers, seed_everything

from peft import LoraConfig, get_peft_model

import torch

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

import grpc
import grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
import pynvml
import threading
# import evaluate # HuggingFace
from metric_util import FluxdbExporter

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
    if config['task'] == "text_generation":
        data_dir = os.path.join('data', config['dataset'])
        train_file_path = os.path.join(data_dir, 'train.bin')
        val_file_path = os.path.join(data_dir, 'val.bin')

        # Create datasets
        train_dataset = TextDataset(train_file_path, config['block_size'])
        val_dataset = TextDataset(val_file_path, config['block_size'])
    elif config['task'] == "question_answering":
        data_dir = os.path.join('data', config['dataset'])
        train_file_path = os.path.join(data_dir, f"train_{config['model']}.bin")
        val_file_path = os.path.join(data_dir, f"val_{config['model']}.bin")

        # Create datasets
        train_dataset = torch.load(train_file_path, weights_only=False)
        val_dataset = torch.load(val_file_path, weights_only=False)
    else:
        raise ValueError(f"Task {config['task']} not supported")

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
        for batch_idx, batch in tqdm(enumerate(val_dataloader)):
            if batch_idx >= eval_iters:
                break

            if config['task'] == "text_generation":
                X, Y = batch
                if device_type == 'cuda':
                    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                    X, Y = X.to(config['device'], non_blocking=True), Y.to(config['device'], non_blocking=True)
                else:
                    X, Y = X.to(config['device']), Y.to(config['device'])

                logits, loss = model(X, Y)
            else:
                if device_type == 'cuda':
                    batch = {k: v.to(config['device'], non_blocking=True) for k, v in batch.items()}
                else:
                    batch = {k: v.to(config['device']) for k, v in batch.items()}

                outputs = model(**batch)
                loss = outputs.loss

            losses[0] += loss.item() # summing up batch loss
            losses[1] += 1           # count steps

            inner_pbar.update(1)
    
    val_loss = losses[0] / losses[1]
    inner_pbar.close()
    print(f"Validation Loss: {val_loss:.4f}")
    
    model.train()

    return val_loss

@torch.no_grad()
def evaluate_val_loss_and_metrics(model, config, val_loader):
    model_was_training = model.training
    model.eval()

    device = config['device']
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    eval_iters = len(val_loader) if config['eval_iters'] == -1 else config['eval_iters']

    loss_sum = 0.0
    step_count = 0

    do_qa = (config.get('task') == 'question_answering')
    em_count = 0.0
    f1_sum = 0.0
    n_total = 0

    pbar = tqdm(range(eval_iters), colour="green", desc="Validation (loss + metrics)")
    for batch_idx, batch in enumerate(val_loader):
        if batch_idx >= eval_iters:
            break

        if config['task'] == "text_generation":
            X, Y = batch
            if device_type == 'cuda':
                X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
            else:
                X, Y = X.to(device), Y.to(device)
            logits, loss = model(X, Y)

        elif config['task'] == "question_answering":
            if device_type == 'cuda':
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            else:
                batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            pred_s_raw = start_logits.argmax(dim=-1)
            pred_e_raw = end_logits.argmax(dim=-1)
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

            em_count += em.sum().item()
            f1_sum += f1.sum().item()
            n_total += s.size(0)

        else:
            raise ValueError("Unknown task")

        loss_sum += float(loss.item())
        step_count += 1
        pbar.update(1)

    pbar.close()
    val_loss = loss_sum / max(step_count, 1)

    if model_was_training:
        model.train()

    if do_qa:
        return val_loss, {
            "exact_match": 100.0 * em_count / max(n_total, 1),
            "f1": 100.0 * f1_sum / max(n_total, 1),
        }
    else:
        return val_loss, None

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
    parser.add_argument('--rpc_worker_rank', type=int, required=True, help='Rank of the worker. Should be from 0 to num_workers-1.')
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

# def get_gpu_utilization(gpu_index=0):
#     pynvml.nvmlInit()
#     handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
#     util = pynvml.nvmlDeviceGetUtilizationRates(handle)
#     return util.gpu

# class GrafanaStats:
#     """
#     NOTE additional dependencies are required:
#     - pip install influxdb-client       # influxDB
#     - pip install nvidia-ml-py3         # GPU util
#     """
#     def __init__(self):
#         # secrets
#         self.url = os.getenv("E2E3A_INFLUX_URL")
#         self.org = os.getenv("E2E3A_INFLUX_ORG")
#         self.bucket = "e2e3a_hybrid_lora"
#         self.token = os.getenv("E2E3A_INFLUX_TOKEN")
#         # InfluxDB client and write API
#         self.client = InfluxDBClient(url=self.url, token=self.token)
#         self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
#         # other stats variable
#         self.loss_val = -1.0
#         self.f1_val = -1.0
#         self.em_val = -1.0
#         self.loss_train = -1.0
#         self.curr_epoch = 0
#         self.curr_clientID = -1
#         self.tot_data_received = 0          # total data received
#         self.gpu_util = 0                   # GPU utilization
#         self.rtt_latest = 0.0               # Latest RTT
#         self.rtt_all = 0.0                  # Cumulative RTT
#         self.rtt_counter = 0                # 
    
#     def report(self):
#         points = []
#         _ts = int(time.time_ns())
#         points.append(
#             Point("pretraining")
#             .tag("type", "loss_train")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", self.loss_train)
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "loss_val")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", self.loss_val)
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "f1_val")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", self.f1_val)
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "em_val")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", self.em_val)
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "bytes_received")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", float(self.tot_data_received / (1024 ** 3)))
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "gpu_util")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", float(self.gpu_util))
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         points.append(
#             Point("pretraining")
#             .tag("type", "rtt_latest")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", float(self.rtt_latest))
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )
#         _avg_value = 0
#         if self.rtt_counter != 0:
#             _avg_value = self.rtt_all / self.rtt_counter
#         points.append(
#             Point("pretraining")
#             .tag("type", "rtt_avg")
#             .tag("client", f"Worker {self.curr_clientID}")
#             .field("value", float(_avg_value))
#             .field("epoch", self.curr_epoch)
#             .time(_ts, WritePrecision.NS)
#         )

#         for p in points:
#             print("Writing:", p.to_line_protocol())
#         self.write_api.write(bucket=self.bucket, org=self.org, record=points)
    
#     def close(self):
#         # clean up grpc channel
#         self.client.close()

def log_gpu_utilization(fstats: FluxdbExporter | None, device_index, interval_sec: float = 1.0):
    while True:
        try:
            gpu_utilization = torch.cuda.utilization(device_index)
            if fstats is not None:
                fstats.report_gpu_utilization(gpu_utilization)
        except Exception as e:
            print(f"gpu poll error: {e}")
        time.sleep(interval_sec)

def main():
    args = parse_arguments()
    # visualization: init
    fstats: FluxdbExporter | None = None
    fstats = FluxdbExporter()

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

    # We get everything from the arguments
    rpc_master_addr = args.rpc_master_addr
    rpc_master_port = args.rpc_master_port
    rpc_num_workers = args.rpc_num_workers
    rpc_worker_rank = args.rpc_worker_rank
    fstats.this_client_id = rpc_worker_rank
    local_rank = args.local_rank

    # Initialize gRPC channel and stub for the parameter server
    channel = grpc.insecure_channel(f"{rpc_master_addr}:{rpc_master_port}")
    ps_stub = parameter_server_pb2_grpc.ParameterServerStub(channel)

    # Set the training device based on the local rank
    if 'cuda' in config['device']:
        device = f'cuda:{args.local_rank}'
        torch.cuda.set_device(device)
        config['device'] = device
    else:
        # Use CPU for training
        device = config['device']

    saving_dir = os.path.join(config['out_dir'], f"worker_{rpc_worker_rank}")
    config['out_dir'] = saving_dir
    os.makedirs(config['out_dir'], exist_ok=True)

    # Create logger
    logger = create_logger(config['out_dir'], config)

    # Model initialization
    seed_everything(RANDOM_SEED + rpc_worker_rank)  # Use different seeds for each worker
    model_args = dict(n_layer=config['n_layer'], n_head=config['n_head'], n_embd=config['n_embd'], block_size=config['block_size'],
                      bias=config['bias'], vocab_size=config['vocab_size'], dropout=config['dropout'])
    model, checkpoint = initialize_model(model_args, config['init_from'], config['out_dir'], device, 
                                         training_task=config['task'], model_name=config['model'])
    
        
    #####################################################################    
    # Define the LoRA configuration
    
    # TODO: Add fully connected layers or not? 
    
    lora_config = LoraConfig(
        r=8,  # Low-rank dimension
        lora_alpha=32,  # Scaling factor #8? 
        lora_dropout=0.1,  # Dropout probability
        target_modules=['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'],  # Target layers to apply LoRA
    )
    
    def set_requires_grad(model, lora, llm):
            """
            Sets the requires_grad attribute for LoRA and LLM parameters.

            Args:
                model (torch.nn.Module): The model whose parameters are to be modified.
                lora (bool): If True, sets requires_grad=True for LoRA parameters.
                llm (bool): If True, sets requires_grad=True for LLM parameters.
            """
            for name, param in model.named_parameters():
                if 'lora' in name or 'qa_output' in name:
                    param.requires_grad = lora
                else:
                    param.requires_grad = llm
    
    if torch.cuda.is_available():
        gpu_logging_thread = threading.Thread(
            target=log_gpu_utilization,
            args=(fstats, torch.cuda.current_device()),
            daemon=True,
        )
        gpu_logging_thread.start()
    
    # Wrap GPT model with PEFT
    model = get_peft_model(model, lora_config)
    
    if config['task'] == "question_answering":
        for name, param in model.named_parameters():
            if 'qa_output' in name:
                # Because this layer is not pretrained, we need to allow it to be trainable along with the lora adapter layers
                print_color(f"{name}: Before setting requires_grad = {param.requires_grad}", 'yellow')
                param.requires_grad = True  
                print_color(f"{name}: After setting requires_grad = {param.requires_grad}", 'yellow')

    

    set_requires_grad(model, lora=False, llm=True)
    for name, param in model.named_parameters():
                    if param.requires_grad:
                        print_color(f"Trainable parameter: {name}", 'green')
                
    #####################################################################

    # Synchronize initial model parameters
    if rpc_worker_rank == 0:
        # Worker 0 sends its model to the parameter server
        buffer = io.BytesIO()
        torch.save(model, buffer)
        serialized_model = buffer.getvalue()

        def model_generator():
            for i in range(0, len(serialized_model), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.ModelRequest(model_chunk=serialized_model[i:i+GRPC_CHUNK_SIZE])

        # Get the size in bytes
        model_size_bytes = len(serialized_model)

        # Convert to MB
        model_size_mb = model_size_bytes / (1024 * 1024)

        print(f"Model size: {model_size_bytes} bytes ({model_size_mb:.2f} MB)")

        ps_stub.ReceiveInitialModel(model_generator())
        print(f"Sent initial model to the parameter server for worker {rpc_worker_rank}")
        fstats.data_sent_tot += model_size_bytes
    else: 
        # Other workers receive the initial model from the parameter server
        _cnt=0
        _total_mb=0.0
        print("Receiving initial model from parameter server...", flush=True)
        model_buffer = io.BytesIO()
        for response in ps_stub.SendInitialModel(parameter_server_pb2.EmptyRequest()):
            _cnt += 1
            model_buffer.write(response.model_chunk)
            _total_mb += len(response.model_chunk) / 1e6
            if _cnt % 50 == 0:
                print(f"  Received {_cnt} chunks ~{_total_mb:.2f} MB", flush=True)
        print(f"Finished receiving model: total {_cnt} chunks", flush=True)
    
        model_buffer.seek(0)
        model = torch.load(model_buffer, weights_only=False)
        model = model.to(device)
        fstats.data_received_tot += len(model_buffer.getvalue())
    fstats.report()

    print_color(f"Model initialized and synchronized for worker {rpc_worker_rank}")
    # model = model.to(device)

    # report number of parameters
    model.print_trainable_parameters()

    # Create a cpu model for global synchronization
    global_sync_model = copy.deepcopy(model).to('cpu')  # model for parameter server synchronization, placed on CPU
            
    print_layer_params(model, rpc_worker_rank, logger)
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

    # Initialize DataLoader
    train_loader, val_loader = init_dataloader(config)
    max_iters = len(train_loader) * config['num_epochs']
    config['lr_decay_iters'] = max_iters  # set the lr decay iters based on the max iters
        
    # Create the local/gloabl step optimier 
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    

                        
    
    set_requires_grad(model, lora=False, llm=True)
    llm_local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), 
                                                device_type, print_info=True)
    
    set_requires_grad(model, lora=True, llm=False)
    lora_local_optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), 
                                                device_type, print_info=True)
    
    #####################################################################################
    # # Identify LoRA and LLM parameters
    # lora_params = [param for name, param in model.named_parameters() if 'lora' in name]
    # llm_params = [param for name, param in model.named_parameters() if 'lora' not in name]

    # # Create optimizer with parameter groups
    # optimizer = torch.optim.AdamW([
    #     {'params': lora_params, 'lr': config['lora_learning_rate']},
    #     {'params': llm_params, 'lr': config['llm_learning_rate'], 'weight_decay': config['weight_decay']}
    # ])
    #####################################################################################
    
    # TODO: Add LLM optimizer (?)
    # if checkpoint is not None:  # if resuming training
    #     local_optimizer.load_state_dict(checkpoint['optimizer'])
    checkpoint = None # free up memory
    checkpoint_manager = CheckpointManager(out_dir=config['out_dir'], max_checkpoints=config['max_checkpoints'])    # manage checkpoints saving
    
    # Training loop
    t0 = time.time()
    iter_num = 0
    dummy_iter_num = 1
    best_val_loss = 1e9
    if checkpoint is not None:
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']

    model.train()
    llm_local_optimizer.zero_grad(set_to_none=True)
    lora_local_optimizer.zero_grad(set_to_none=True)
    
    print_color("starting training...", 'yellow')
    for epoch in range(config['num_epochs']):
        fstats.epoch_curr = epoch
        fstats.epoch_tot = config['num_epochs']
        fstats.step_tot = len(train_loader)
        logger.info(
            f"epoch {epoch:05d} "
            f"| num_steps_per_epoch {len(train_loader)} "
            )
        for batch_idx, batch in enumerate(train_loader):
            fstats.step_curr = iter_num
            if iter_num == 0:
                very_first_iter_start_time_ms = (time.time() - t0) * 1000
                print_color(f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms", 'yellow')
                logger.info(f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms")
                
                print_color(f"First batch: {batch}", 'yellow')
                
            if config['task'] == "text_generation":
                X, Y = batch
                if device_type == 'cuda':
                    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                    X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
                else:
                    X, Y = X.to(device), Y.to(device)
            elif config['task'] == "question_answering":
                if device_type == 'cuda':
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                else:
                    batch = {k: v.to(device) for k, v in batch.items()}
            else:
                raise ValueError("Unknown task")

                
            config['LoRA_par_local_update'] = 5
            # Toggling requires_grad based on dummy_iter_num
            if dummy_iter_num == 1:
                print_color("Initial phase: Enabling LoRA parameters, freezing LLM parameters.", 'cyan')
                set_requires_grad(model, lora=True, llm=False)
                # Reconfigure the optimizer to include LoRA parameters
                local_optimizer = lora_local_optimizer
                # Log trainable parameters
                print_color("Trainable parameters after enabling LoRA:", 'green')
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print_color(f"Trainable parameter: {name}", 'green')
            
            
            elif dummy_iter_num == config['LoRA_par_local_update']+1:
                print_color("Switch phase: Freezing LoRA parameters, enabling LLM parameters.", 'cyan')
                set_requires_grad(model, lora=False, llm=True)
                # Reconfigure the optimizer to include LLM parameters
                local_optimizer = llm_local_optimizer
                # Log trainable parameters
                print_color("Trainable parameters after enabling LLM:", 'green')
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print_color(f"Trainable parameter: {name}", 'green')
            
            # determine and set the learning rate for this iteration
            lr = get_lr(iter_num, config['warmup_iters'], config['learning_rate'], config['lr_decay_iters'], config['min_lr']) if config['decay_lr'] else config['learning_rate']
            for param_group in local_optimizer.param_groups:
                param_group['lr'] = lr
            fstats.lr_curr = lr
                
            
            #####################################################################################    
            # Phase Switching Logic
            # if dummy_iter_num == 1:
            #     set_requires_grad(model, lora=True, llm=False)
            #     # Freeze LLM parameters by setting their learning rate to zero
            #     for group in optimizer.param_groups:
            #         if group['params'] in lora_params:
            #             group['lr'] = config['lora_learning_rate']
            #         else:
            #             group['lr'] = 0
                
            
            # elif dummy_iter_num == config['LoRA_par_local_update'] + 1:
            #     set_requires_grad(model, lora=False, llm=True)
            #     # Freeze LoRA parameters by setting their learning rate to zero
            #     for group in optimizer.param_groups:
            #         if group['params'] in lora_params:
            #             group['lr'] = 0
            #         else:
            #             group['lr'] = config['llm_learning_rate']
            #####################################################################################
            

            if iter_num > 0 and iter_num % config['global_sync_iters'] == 0:    # global sync with ps
                dummy_iter_num = 0
                print_color(f"Global sync at iter {iter_num}", 'cyan')
                logger.info(f"Global sync at iter {iter_num}")
                # trained_model_state = model.to('cpu').state_dict()  # copy the model state to CPU
                trained_model = model.to('cpu')

                # grads = [p.grad.clone() for p in global_sync_model.parameters() if p.requires_grad]

                # Compute gradients and store them in a list simultaneously

                set_requires_grad(trained_model, lora=False, llm=True)

            
                # # Set the global_sync_model gradients to be the difference between global_sync_model and trained_model_state
                # # Get the gradients from the global_sync_model
                grads = []
                for (name1, param1), (name2, param2) in zip(global_sync_model.named_parameters(), trained_model.named_parameters()):
                    assert name1 == name2, "Model parameters do not match"
                    
                    if param2.requires_grad:
                        # Compute gradient as difference and store it in param1.grad
                        param1.grad = param1.data.clone().detach() - param2.data.clone().detach()

                        # Collect gradient in the list
                        grads.append(param1.grad.clone())


                # Serialize gradients
                buffer = io.BytesIO()
                torch.save(grads, buffer)
                serialized_grads = buffer.getvalue()

                model_size_bytes = len(serialized_grads)

                print(f"Model size: {model_size_bytes} bytes")
            

                # Send gradients to the parameter server in chunks
                def gradient_generator():
                    for i in range(0, len(serialized_grads), GRPC_CHUNK_SIZE):
                        yield parameter_server_pb2.GradientRequest(gradient_chunk=serialized_grads[i:i+GRPC_CHUNK_SIZE])

                _sync_start = time.time()
                try:
                    response = ps_stub.ReceiveGradients(gradient_generator())  # Sending gradients
                    print("Update successful, start to fetch")
                except Exception as e:
                    print(f"Error sending gradients: {e}")
                fstats.data_sent_tot += model_size_bytes
                # fstats.report()
                _idle_start = time.time()
                _idle_end = None
                # Fetch the updated parameters
                updated_params_buffer = io.BytesIO()
                for response in ps_stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                    _chunk_size = len(response.parameter_chunk)
                    fstats.data_received_tot += _chunk_size
                    updated_params_buffer.write(response.parameter_chunk)
                    if _idle_end is None:
                        _idle_end = time.time()
                
                _sync_end = time.time()
                fstats.idle_latest = float(_idle_end - _idle_start)
                fstats.idle_all += fstats.idle_latest
                fstats.rtt_counter += 1
                fstats.rtt_latest = float(_sync_end - _sync_start) - fstats.idle_latest
                fstats.rtt_all += fstats.rtt_latest
                
                fstats.big_steps_latest = 0
                fstats.report()

                updated_params_buffer.seek(0)
                updated_params = torch.load(updated_params_buffer, weights_only=False)

               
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

                print_color("Model parameters after global sync:", 'red')
                print_layer_params(model, rpc_worker_rank, logger, log_only=True)
                print_layer_params(global_sync_model, rpc_worker_rank, logger, log_only=True)
                
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print_color(f"Trainable parameter: {name}", 'green')
                        
                
                for name, param in global_sync_model.named_parameters():
                    if param.requires_grad:
                        print_color(f"Trainable parameter: {name}", 'blue')
                
                
            # evaluate the loss on train/val sets and write checkpoints
            if iter_num % config['eval_interval'] == 0 and rpc_worker_rank != 1:
                val_loss, qa_metrics = evaluate_val_loss_and_metrics(model, config, val_loader)
                fstats.loss_eval = val_loss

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

                if qa_metrics is not None:
                    em = qa_metrics.get("exact_match", 0.0)
                    f1 = qa_metrics.get("f1", 0.0)
                    fstats.em_val = em
                    fstats.f1_val = f1
                    print(f"EM {em:.2f} | F1 {f1:.2f}")
                    logger.info(f"EM {em:.2f} | F1 {f1:.2f}")
                fstats.report()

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
                            f"{iter_num}-{epoch}-{round(val_loss, 4)}.pt"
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

            # Perform forward and backward pass
            with ctx:
                if config['task'] == "text_generation":
                    logits, loss = model(X, Y)
                elif config['task'] == "question_answering":
                    outputs = model(**batch)
                    loss = outputs.loss
                else:
                    raise ValueError("Unknown task")
            
            # backward pass, with gradient scaling if training in fp16
            scaler.scale(loss).backward()

            # clip the gradients if necessary
            if config['grad_clip'] != 0.0:
                scaler.unscale_(local_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
                    
                # step the optimizer and scaler if training in fp16
                scaler.step(local_optimizer)
                scaler.update()
                # flush the gradients as soon as we can, no need for this memory anymore
                llm_local_optimizer.zero_grad(set_to_none=True)
                lora_local_optimizer.zero_grad(set_to_none=True)

            # timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if iter_num % config['log_interval'] == 0:
                # get loss as float. note: this is a CPU-GPU sync point
                lossf = loss.item()
                fstats.loss_train = float(lossf)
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
            iter_num += 1
            fstats.big_steps_latest += 1
            fstats.big_steps_all += 1
            dummy_iter_num += 1

            # visualization
            # fstats.gpu_util = get_gpu_utilization(local_rank)
            fstats.report()

    fstats.close()
    # Clean up gRPC channel
    channel.close()

if __name__ == '__main__':
    main()
