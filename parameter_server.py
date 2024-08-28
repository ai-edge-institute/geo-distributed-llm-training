import threading
import argparse
from threading import Lock

import torch
from torch import optim

import threading
import torch
import grpc
from concurrent import futures
import parameter_server_pb2
import parameter_server_pb2_grpc
import io

from model.gpt2 import GPT
from model.gpt2 import GPTConfig as ModelConfig
from model.gpt2 import CausalSelfAttention, MLP

from utils.utils import load_yaml_config, update_default_configs, print_color
from utils.training_utils import DEFAULT_CONFIG, initialize_model, print_layer_params, configure_optimizers

class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, config, num_workers):
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.batch_update_size = num_workers
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.phase = "RECEIVING"  # Can be "RECEIVING" or "SENDING"

    def ReceiveGradients(self, request, context):
        # Deserialize gradients
        buffer = io.BytesIO(request.serialized_gradients)
        grads = torch.load(buffer)

        with self.condition:
            while self.phase != "RECEIVING":
                self.condition.wait()

            if self.accumulated_grads is None:
                self.accumulated_grads = [g.clone() for g in grads]
            else:
                for acc_grad, grad in zip(self.accumulated_grads, grads):
                    acc_grad += grad

            self.curr_update_size += 1

            if self.curr_update_size >= self.batch_update_size:
                # Average the gradients
                for grad in self.accumulated_grads:
                    grad /= self.batch_update_size

                self.phase = "SENDING"
                self.condition.notify_all()
            
        return parameter_server_pb2.EmptyResponse()

    def SendAveragedGradients(self, request, context):
        with self.condition:
            while self.phase != "SENDING":
                self.condition.wait()

            # Serialize averaged gradients
            buffer = io.BytesIO()
            torch.save(self.accumulated_grads, buffer)
            serialized_grads = buffer.getvalue()

            self.curr_update_size -= 1

            if self.curr_update_size == 0:
                # Reset for next round
                self.accumulated_grads = None
                self.phase = "RECEIVING"
                self.condition.notify_all()

        return parameter_server_pb2.GradientResponse(serialized_gradients=serialized_grads)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--grpc_max_thread', type=int, default=10, help='Max number of threads for the gRPC server.')
    parser.add_argument('--config', type=str, help='Path to the YAML configuration file.')
    args = parser.parse_args()

    return args

def serve(config, rpc_master_port, rpc_num_workers, grpc_max_thread):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=grpc_max_thread))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServer(config, rpc_num_workers), server)
    server.add_insecure_port(f'[::]:{rpc_master_port}')
    print(f"Parameter server starting on [::]:{rpc_master_port}")
    server.start()
    server.wait_for_termination()

def main():
    args = parse_arguments()
    rpc_master_port = args.rpc_master_port
    rpc_num_workers = args.rpc_num_workers
    grpc_max_thread = args.grpc_max_thread

    config = DEFAULT_CONFIG
    # Load and merge YAML configuration if provided
    yaml_config = load_yaml_config(args.config)
    config = update_default_configs(config, yaml_config)

    serve(config, rpc_master_port, rpc_num_workers, grpc_max_thread)


if __name__ == "__main__":
    main()