import threading
import argparse

import torch
from torch import optim

import threading
import torch
import grpc
from concurrent import futures
import grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from utils.utils import load_yaml_config, update_default_configs, print_color
from utils.training_utils import DEFAULT_CONFIG, GRPC_CHUNK_SIZE

from enum import Enum

class Phase(Enum):
    RECEIVING = 1
    SENDING = 2

class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, config, num_workers):
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.batch_update_size = num_workers
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.phase = Phase.RECEIVING
        self.chunk_size = GRPC_CHUNK_SIZE
        print_color(f"Parameter Server initialized with {num_workers} workers", "yellow")

    def ReceiveGradients(self, request_iterator, context):
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(request.gradient_chunk)
        
        buffer.seek(0)
        grads = torch.load(buffer)

        with self.condition:
            while self.phase != Phase.RECEIVING:
                self.condition.wait()

            if self.accumulated_grads is None:
                self.accumulated_grads = [g.clone() for g in grads]
            else:
                for acc_grad, grad in zip(self.accumulated_grads, grads):
                    acc_grad += grad

            self.curr_update_size += 1
            print(f"Received gradients from worker. Current update size: {self.curr_update_size}/{self.batch_update_size}")

            if self.curr_update_size >= self.batch_update_size:
                # Average the gradients
                for grad in self.accumulated_grads:
                    grad /= self.batch_update_size

                self.phase = Phase.SENDING
                print("All gradients received. Switching to SENDING phase.")
                self.condition.notify_all()
        
        return parameter_server_pb2.EmptyResponse()

    def SendAveragedGradients(self, request, context):
        with self.condition:
            while self.phase != Phase.SENDING:
                self.condition.wait()

            # Serialize averaged gradients
            buffer = io.BytesIO()
            torch.save(self.accumulated_grads, buffer)
            serialized_grads = buffer.getvalue()

            for i in range(0, len(serialized_grads), self.chunk_size):
                chunk = serialized_grads[i:i+self.chunk_size]
                yield parameter_server_pb2.GradientResponse(gradient_chunk=chunk)

            self.curr_update_size -= 1
            print(f"Sent averaged gradients. Remaining updates: {self.curr_update_size}")

            if self.curr_update_size == 0:
                # Reset for next round
                self.accumulated_grads = None
                self.phase = Phase.RECEIVING
                print("All gradients sent. Switching back to RECEIVING phase.")
                self.condition.notify_all()

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--config', type=str, help='Path to the YAML configuration file.')
    args = parser.parse_args()

    return args

def serve(config, rpc_master_port, rpc_num_workers):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=rpc_num_workers))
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

    config = DEFAULT_CONFIG
    # Load and merge YAML configuration if provided
    yaml_config = load_yaml_config(args.config)
    config = update_default_configs(config, yaml_config)

    serve(config, rpc_master_port, rpc_num_workers)


if __name__ == "__main__":
    main()