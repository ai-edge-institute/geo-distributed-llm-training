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

from utils.utils import print_color
from utils.training_utils import GRPC_CHUNK_SIZE

from enum import Enum, auto

class Phase(Enum):
    INIT_RECEIVING = auto()
    INIT_SENDING = auto()
    RECEIVING = auto()
    SENDING = auto()

class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, num_workers):
        self.lock = threading.Lock()
        self.init_condition = threading.Condition(self.lock)
        self.grad_condition = threading.Condition(self.lock)
        self.batch_update_size = num_workers
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.phase = Phase.INIT_RECEIVING
        self.chunk_size = GRPC_CHUNK_SIZE
        self.initial_state = None
        self.init_send_counter = num_workers - 1
        print_color(f"Parameter Server initialized with {num_workers} workers", "yellow")

    def ReceiveGradients(self, request_iterator, context):
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(request.gradient_chunk)
        
        buffer.seek(0)
        grads = torch.load(buffer)

        with self.grad_condition:
            while self.phase != Phase.RECEIVING:
                self.grad_condition.wait()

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
                self.grad_condition.notify_all()
        
        return parameter_server_pb2.EmptyResponse()

    def SendAveragedGradients(self, request, context):
        with self.grad_condition:
            while self.phase != Phase.SENDING:
                self.grad_condition.wait()

            buffer = io.BytesIO()
            torch.save(self.accumulated_grads, buffer)
            serialized_grads = buffer.getvalue()

        for i in range(0, len(serialized_grads), self.chunk_size):
            chunk = serialized_grads[i:i + self.chunk_size]
            yield parameter_server_pb2.GradientResponse(gradient_chunk=chunk)

        with self.grad_condition:
            self.curr_update_size -= 1
            print(f"Sent averaged gradients. Remaining updates: {self.curr_update_size}")

            if self.curr_update_size == 0:
                self.accumulated_grads = None
                self.phase = Phase.RECEIVING
                print("All gradients sent. Switching back to RECEIVING phase.")
                self.grad_condition.notify_all()

    def ReceiveInitialParameter(self, request_iterator, context):
        with self.init_condition:
            assert self.phase == Phase.INIT_RECEIVING, "Parameter Server is not in INIT_RECEIVING phase in the beginning of the training"

            buffer = io.BytesIO()
            for request in request_iterator:
                buffer.write(request.parameter_chunk)
            
            buffer.seek(0)
            self.initial_state = torch.load(buffer)
            print("Received initial parameters from worker 0")
            
            self.phase = Phase.INIT_SENDING
            print("Switching to INIT_SENDING phase.")
            self.init_condition.notify_all()

        return parameter_server_pb2.EmptyResponse()

    def SendInitialParameter(self, request, context):
        with self.init_condition:
            while self.phase != Phase.INIT_SENDING:
                self.init_condition.wait()

            if self.initial_state is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "Initial parameters not set")
            
            buffer = io.BytesIO()
            torch.save(self.initial_state, buffer)
            serialized_state = buffer.getvalue()

        for i in range(0, len(serialized_state), self.chunk_size):
            chunk = serialized_state[i:i + self.chunk_size]
            yield parameter_server_pb2.ParameterResponse(parameter_chunk=chunk)

        with self.init_condition:
            self.init_send_counter -= 1
            print(f"Sent initial parameters to a worker. Remaining workers: {self.init_send_counter}")

            if self.init_send_counter == 0:
                self.phase = Phase.RECEIVING
                print("All initial parameters sent. Switching to RECEIVING phase.")
                self.init_condition.notify_all()
                self.grad_condition.notify_all()  # Notify gradient-related methods that we're now in RECEIVING phase

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    args = parser.parse_args()

    return args

def serve(rpc_master_port, rpc_num_workers):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=rpc_num_workers))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServer(rpc_num_workers), server)
    server.add_insecure_port(f'[::]:{rpc_master_port}')
    print(f"Parameter server starting on [::]:{rpc_master_port}")
    server.start()
    server.wait_for_termination()

def main():
    args = parse_arguments()
    rpc_master_port = args.rpc_master_port
    rpc_num_workers = args.rpc_num_workers

    serve(rpc_master_port, rpc_num_workers)


if __name__ == "__main__":
    main()