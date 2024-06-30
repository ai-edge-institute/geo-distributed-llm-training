import threading
import argparse
import os
import pickle
import inspect
from threading import Lock

import torchvision
import torch
import torch.distributed.rpc as rpc
from torch import optim

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig
from model.gpt2 import CausalSelfAttention, MLP

from utils.utils import load_yaml_config, update_default_configs, print_color
from utils.training_utils import RANDOM_SEED, initialize_model, print_layer_params, configure_optimizers

# The global parameter server instance.
parameter_server = None
# A lock to ensure we only have one parameter server.
global_lock = Lock()

class ParameterServer(object):
    def __init__(self, config, num_workers):
        # Set seed for reproducibility
        torch.manual_seed(1024)

        # Model initialization
        model_args = dict(n_layer=config['n_layer'], n_head=config['n_head'], 
                        n_embd=config['n_embd'], block_size=config['block_size'],
                        bias=config['bias'], vocab_size=config['vocab_size'], 
                        dropout=config['dropout'])
        model, checkpoint = initialize_model(model_args, config['init_from'], config['out_dir'], torch.device('cpu'))   # Initialize the model on CPU
        print_color("Model initialized on PS.", 'yellow')
        print_layer_params(model)

        self.model = model  # Remember this is the raw model without and FSDP wrapper
        self.lock = threading.Lock()
        self.future_model = torch.futures.Future()
        self.batch_update_size = num_workers    # number of workers to wait for before updating the model
        self.curr_update_size = 0
        self.zero_grad()

    def get_model(self):
        return self.model
    
    def zero_grad(self):
        for p in self.model.parameters():
            p.grad = torch.zeros_like(p)
    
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
                averaged_grads = [p.grad.clone() for p in self.model.parameters()]
                self.curr_update_size = 0
                self.zero_grad()
                # by setting the result on the Future object, all previous
                # requests expecting this updated model will be notified and
                # the their responses will be sent accordingly.
                fut.set_result(averaged_grads) # updated model parameters
                self.future_model = torch.futures.Future()

        return fut

def get_parameter_server(config, num_workers, rpc_worker_rank):
    """
    Returns a singleton parameter server to all trainer processes.

    Remote workers will call this function to get a handle to the parameter server.
    """
    global parameter_server

    # Ensure that we get only one handle to the ParameterServer.
    with global_lock:
        if not parameter_server:
            # construct it once
            print(f"Constructing parameter server for worker {rpc_worker_rank}...")
            parameter_server = ParameterServer(config, num_workers)
        else:
            print(f"Reusing existing parameter server for worker {rpc_worker_rank}.")
        return parameter_server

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

    # Initialize RPC for parameter synchronization
    init_rpc_parameter_synchronization(args.rpc_master_addr, args.rpc_master_port, args.rpc_num_workers)

    rpc.shutdown()


if __name__ == "__main__":
    main()