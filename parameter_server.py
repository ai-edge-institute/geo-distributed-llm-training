import threading
import argparse
import os
import pickle
import inspect

import torchvision
import torch
import torch.distributed.rpc as rpc
from torch import optim

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig
from model.gpt2 import CausalSelfAttention, MLP

from utils.utils import load_yaml_config, update_default_configs, print_color

class ParameterServer(object):
    def __init__(self, model, optimizer, num_workers):
        self.model = model  # Remember this is the raw model without and FSDP wrapper
        self.lock = threading.Lock()
        self.future_model = torch.futures.Future()
        self.batch_update_size = num_workers    # number of workers to wait for before updating the model
        self.curr_update_size = 0
        self.optimizer = optimizer
        for p in self.model.parameters():
            p.grad = torch.zeros_like(p)

    def get_model(self):
        return self.model

    @staticmethod
    @rpc.functions.async_execution
    def update_and_fetch_model(ps_rref, grads):
        # Using the RRef to retrieve the local PS instance
        self = ps_rref.local_value()
        with self.lock:
            self.curr_update_size += 1
            # accumulate gradients into .grad field
            for p, g in zip(self.model.parameters(), grads):
                p.grad += g

            # Save the current future_model and return it to make sure the
            # returned Future object holds the correct model even if another
            # thread modifies future_model before this thread returns.
            fut = self.future_model

            if self.curr_update_size >= self.batch_update_size:
                # update the model
                for p in self.model.parameters():
                    p.grad /= self.batch_update_size
                self.curr_update_size = 0
                self.optimizer.step()
                self.optimizer.zero_grad()
                # by settiing the result on the Future object, all previous
                # requests expecting this updated model will be notified and
                # the their responses will be sent accordingly.
                fut.set_result(self.model) # updated model parameters
                self.future_model = torch.futures.Future()

        return fut

def initialize_model(model_args, init_from, out_dir):
    if init_from == 'scratch':
        print_color("Initializing a new model from scratch", 'yellow')
        if model_args['vocab_size'] is None:
            print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
            model_args['vocab_size'] = 50304
        gptconf = ModelConfig(**model_args) # Update the model configuration based on the provided arguments
        model = GPT(gptconf)
    elif init_from == 'resume':
        print_color(f"Resuming training from {out_dir}", 'yellow')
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
        print_color(f"Initializing from OpenAI GPT-2 weights: {init_from}", 'yellow')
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
    model.to('cpu') # Explicitly ensure the model is on CPU for PS

    return model, checkpoint if init_from == 'resume' else None

def configure_optimizers(model, weight_decay, learning_rate, betas, device_type):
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
    print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
    print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    # Create AdamW optimizer and use the fused version if it is available
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == 'cuda'
    extra_args = dict(fused=True) if use_fused else dict()
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    print(f"using fused AdamW: {use_fused}")

    return optimizer

def init_rpc_parameter_synchronization(rpc_master_addr, rpc_master_port, rpc_num_workers):
    # We will use RPC for parameter synchronization

    rpc_world_size = rpc_num_workers + 1  # Number of workers + 1 for the parameter server

    print(f"Initializing RPC for parameter server...")

    rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
        init_method=f"tcp://{rpc_master_addr}:{rpc_master_port}",
    )

    rpc.init_rpc(
        f"ps",
        rank=0,
        world_size=rpc_world_size,
        rpc_backend_options=rpc_backend_options
    )

    print(f"Parameter server: RPC initialized.")

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a GPT model.")
    parser.add_argument('--config', type=str, help='Path to the YAML configuration file.')
    parser.add_argument('--rpc_master_addr', type=str, default='localhost', help='Address of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    args = parser.parse_args()

    return args

def main():
    args = parse_arguments()

    # Default configuration, generated based on train.py from nanoGPT repo
    # Can be overridden by the YAML configuration
    config = {
        # "model": "gpt2", # model name, used for logging
        "out_dir": 'out',
        # "max_checkpoints": 10, # maximum number of checkpoints to save
        # "eval_interval": 1000,
        # "log_interval": 1,
        # "eval_iters": 200,   # number of iterations to evaluate for; -1 means all
        # "eval_only": False, # if True, script exits right after the first eval
        # "always_save_checkpoint": True, # if True, always save a checkpoint after each eval
        "init_from": 'scratch', # 'scratch' or 'resume' or 'gpt2*'
        # # wandb logging
        # "wandb_log": False, # disabled by default
        # "wandb_project": 'owt',
        # "wandb_run_name": 'gpt2',   # 'run' + str(time.time())
        # # data
        "dataset": 'openwebtext',
        # "gradient_accumulation_steps": 20,   # used to simulate larger batch sizes 
        #                                     # in local device (CPU or GPU)
        # "batch_size": 12,           # XXX: Can we have different batch sizes for different processes?
        #                             # if "gradient_accumulation_steps" is set, this is the per-GPU micro-batch size
        # "eval_batch_size": 12,     # batch size for validation set; 
        #                             # This batch size should be the same across all processes
        "block_size": 1024, # context length
        "vocab_size": None, # DO NOT SET MANUALLY, will be inferred from the dataset
        # model
        "n_layer": 12,
        "n_head": 12,
        "n_embd": 768,
        "dropout": 0.0, # for pretraining 0 is good, for finetuning try 0.1+
        "bias": False,  # do we use bias inside LayerNorm and Linear layers?
        # # training
        # "num_epochs": 1,    # number of epochs to train for
        #                     # FIXME: iters. per epoch can be different when batch size is different across processes
        # # adamw optimizer
        "learning_rate": 6e-4,  # max learning rate
        "weight_decay": 1e-1,
        "beta1": 0.9,
        "beta2": 0.95,
        # "grad_clip": 1.0,   # clip gradients at this value, or disable if == 0.0
        # # learning rate decay settings
        # "decay_lr": True,   # whether to decay the learning rate
        # "warmup_iters": 2000,   # how many steps to warm up for
        # "lr_decay_iters": None,     # DO NOT SET MANUALLY, will be set automatically;
        #                             # should be ~= max_iters per Chinchilla
        # "min_lr": 6e-5, # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
        # # Distributed training settings
        # "backend": 'nccl',  # 'nccl', 'gloo', etc. 'nccl' for NVLink and 'gloo' for 'PCI-e' communication
        # "sharding_strategy": 'full_shard',  # 'full_shard': Parameters, gradients, and optimizer states are sharded
        #                                     # 'no_shard': Reduced to DDP with no sharding
        #                                     # TODO: support more sharding strategies https://pytorch.org/docs/stable/_modules/torch/distributed/fsdp/api.html#ShardingStrategy
        # # system
        # "device": 'cuda',   # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks. 
        #                     # Only use for single GPU training. For multi-GPU training, override with DDP. 
        # "dtype": 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16', # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
        # "compile": False    # use PyTorch 2.0 to compile the model to be faster; 
        #                     # Disabled for FSDP
    }

    # Load and merge YAML configuration if provided
    yaml_config = load_yaml_config(args.config)
    config = update_default_configs(config, yaml_config)

    # Attempt to derive vocab_size from the dataset
    data_dir = os.path.join('data', config["dataset"])
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta.get('vocab_size')
        if meta_vocab_size:
            config['vocab_size'] = meta_vocab_size
            print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")

    print("PS Configuration:")
    print_color(config, 'yellow')

    # Set seed for reproducibility
    torch.manual_seed(1024)

    # Model initialization
    model_args = dict(n_layer=config['n_layer'], n_head=config['n_head'], 
                      n_embd=config['n_embd'], block_size=config['block_size'],
                      bias=config['bias'], vocab_size=config['vocab_size'], 
                      dropout=config['dropout'])
    model, checkpoint = initialize_model(model_args, config['init_from'], config['out_dir'])
    print_color("Model initialized on PS.", 'yellow')

    device_type = 'cpu' # For PS, we use CPU to do the parameter updates
    optimizer = configure_optimizers(model, config['weight_decay'], config['learning_rate'], (config['beta1'], config['beta2']), device_type)

    # Initialize RPC for parameter synchronization
    init_rpc_parameter_synchronization(args.rpc_master_addr, args.rpc_master_port, args.rpc_num_workers)

    rpc.shutdown()


if __name__ == "__main__":
    main()