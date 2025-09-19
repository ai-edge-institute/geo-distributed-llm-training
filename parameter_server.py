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
from datetime import datetime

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
        self.num_workers = num_workers
        self.batch_update_size = num_workers
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.phase = Phase.INIT_RECEIVING
        self.chunk_size = GRPC_CHUNK_SIZE
        self.model = None
        self.optimizer = None
        self.init_send_counter = num_workers - 1
        print_color(f"Parameter Server initialized with {num_workers} workers", "yellow")

    def ReceiveGradients(self, request_iterator, context):
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(request.gradient_chunk)
        
        buffer.seek(0)
        grads = torch.load(buffer, weights_only=False)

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
                # Assert that the number of accumulated gradients matches the number of model parameters
                # assert len(list(self.model.parameters())) == len(self.accumulated_grads), \
                    # "Mismatch between number of model parameters and accumulated gradients"

                # Average the gradients
                for grad in self.accumulated_grads:
                    grad /= self.batch_update_size

                grad_counter = 0
                # Apply gradients to the model
                for param in self.model.parameters():
                    if param.requires_grad:
                        grad = self.accumulated_grads[grad_counter]
                        assert param.shape == grad.shape, \
                            f"Shape mismatch: param {param.shape}, grad {grad.shape}"
                        param.grad = grad
                        grad_counter += 1
                
                assert grad_counter==len(self.accumulated_grads)

                # Step the optimizer
                self.optimizer.step()
                self.optimizer.zero_grad()

                self.phase = Phase.SENDING
                print("All gradients received and applied. Switching to SENDING phase.")
                self.grad_condition.notify_all()
                
        
        return parameter_server_pb2.EmptyResponse()

    def SendUpdatedParameters(self, request, context):
        # Log entry of the RPC along with the caller's identity
        try:
            _peer = context.peer()
        except Exception:
            _peer = "<unknown>"
        print(f"[PS] SendUpdatedParameters entry: peer={_peer}, phase={self.phase.name}, curr_update_size={self.curr_update_size}", flush=True)

        with self.grad_condition:
            while self.phase != Phase.SENDING:
                self.grad_condition.wait()
            # We are about to start streaming parameters to this peer
            print(f"[PS] SendUpdatedParameters start streaming: peer={_peer}", flush=True)

            buffer = io.BytesIO()
            torch.save(self.model.state_dict(), buffer)
            serialized_state = buffer.getvalue()
        
        _cnt = 0
        _total_mb=0.0
        ts = datetime.now().strftime("%M-%S.%f")[:-3]
        for i in range(0, len(serialized_state), self.chunk_size):
            chunk = serialized_state[i:i + self.chunk_size]
            _cnt += 1
            _total_mb += self.chunk_size / 1024 / 1024
            if _cnt % 50 == 0:
                print(f"  [{ts}] Sending {_cnt} chunks ~{_total_mb:.2f} MB", flush=True)
            yield parameter_server_pb2.ParameterResponse(parameter_chunk=chunk)

        with self.grad_condition:
            self.curr_update_size -= 1
            print(f"Sent updated parameters. Remaining updates: {self.curr_update_size}")
            print(f"[PS] SendUpdatedParameters completed: peer={_peer}, remaining={self.curr_update_size}", flush=True)

            if self.curr_update_size == 0:
                self.accumulated_grads = None
                self.phase = Phase.RECEIVING
                print("All parameters sent. Switching back to RECEIVING phase.")
                self.grad_condition.notify_all()

    def ReceiveInitialModel(self, request_iterator, context):
        with self.init_condition:
            assert self.phase == Phase.INIT_RECEIVING, "Parameter Server is not in INIT_RECEIVING phase"

            buffer = io.BytesIO()
            for request in request_iterator:
                buffer.write(request.model_chunk)
            
            buffer.seek(0)
            self.model = torch.load(buffer, map_location='cpu', weights_only=False)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)   # We are simply applying the gradients directly to the model
            print("Received initial model and initialized optimizer on Parameter Server")
            
            if self.num_workers == 1:
                self.phase = Phase.RECEIVING
                print("Single worker detected. Skipping INIT_SENDING phase and switching directly to RECEIVING phase.")
                self.grad_condition.notify_all()
            else:
                self.phase = Phase.INIT_SENDING
                print("Switching to INIT_SENDING phase.")
            
            self.init_condition.notify_all()

        return parameter_server_pb2.EmptyResponse()

    def SendInitialModel(self, request, context):
        with self.init_condition:
            while self.phase != Phase.INIT_SENDING:
                self.init_condition.wait()

            if self.model is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "Initial model not set")
            
            buffer = io.BytesIO()
            torch.save(self.model, buffer)
            serialized_model = buffer.getvalue()

        for i in range(0, len(serialized_model), self.chunk_size):
            chunk = serialized_model[i:i + self.chunk_size]
            yield parameter_server_pb2.ModelResponse(model_chunk=chunk)

        with self.init_condition:
            self.init_send_counter -= 1
            print(f"Sent initial model to a worker. Remaining workers: {self.init_send_counter}")

            if self.init_send_counter == 0:
                self.phase = Phase.RECEIVING
                print("All initial models sent. Switching to RECEIVING phase.")
                self.init_condition.notify_all()
                self.grad_condition.notify_all()

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    args = parser.parse_args()

    return args

def serve(rpc_master_port, rpc_num_workers):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=100))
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