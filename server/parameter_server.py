import threading
import argparse
import time
import os
import sys
import logging
import copy

import torch

import grpc
from concurrent import futures
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from shared.config import GRPC_CHUNK_SIZE

from enum import Enum, auto


class Phase(Enum):
    INIT_RECEIVING = auto()
    INIT_SENDING = auto()
    RECEIVING = auto()
    SENDING = auto()

class DataCategory(Enum):
    SEND = auto()
    RECEIVE = auto()

class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, num_workers, sync_interval, log_folder, use_low_precision=False):
        self.lock = threading.Lock()
        self.init_condition = threading.Condition(self.lock)
        self.grad_condition = threading.Condition(self.lock)
        self.batch_update_size = num_workers
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.phase = Phase.INIT_RECEIVING
        self.chunk_size = GRPC_CHUNK_SIZE
        self.sync_interval = sync_interval
        self.last_sync_time = None
        self.model = None
        self.optimizer = None
        self.init_send_counter = num_workers - 1

        # Tracking training statistics
        self.total_big_steps = 0
        self.total_aggregated_worker_num = 0

        # Tracking data transfer statistics
        self.total_data_received = 0
        self.total_data_sent = 0

        # Fault tolerance
        self.latest_model_state = None
        self.latest_model_version = -1

        # Set up logging
        self.setup_logger(log_folder)
        self.log_and_print(f"Parameter Server initialized with {num_workers} workers and {sync_interval}s sync interval")

        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32

    def setup_logger(self, log_folder):
        if not os.path.exists(log_folder):
            os.makedirs(log_folder)
        log_file = os.path.join(log_folder, 'parameter_server.log')
        file_handler = logging.FileHandler(log_file, mode='w')
        console_handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        self.logger = logging.getLogger('ParameterServer')
        self.logger.setLevel(logging.INFO)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    def log_and_print(self, message):
        self.logger.info(message)

    def log_data_size(self, data_size, direction):
        size_mb = data_size / (1024 * 1024)
        size_gb = size_mb / 1024
        size_tb = size_gb / 1024

        if size_tb >= 1:
            size_str = f"{size_tb:.2f} TB"
        elif size_gb >= 1:
            size_str = f"{size_gb:.2f} GB"
        else:
            size_str = f"{size_mb:.2f} MB"

        if direction == DataCategory.RECEIVE:
            total_size_mb = self.total_data_received / (1024 * 1024)
            total_size_gb = total_size_mb / 1024
            total_size_tb = total_size_gb / 1024
        else:
            total_size_mb = self.total_data_sent / (1024 * 1024)
            total_size_gb = total_size_mb / 1024
            total_size_tb = total_size_gb / 1024

        if total_size_tb >= 1:
            total_size_str = f"{total_size_tb:.2f} TB"
        elif total_size_gb >= 1:
            total_size_str = f"{total_size_gb:.2f} GB"
        else:
            total_size_str = f"{total_size_mb:.2f} MB"

        if direction == DataCategory.RECEIVE:
            self.log_and_print(f"Received {size_str} of data. Total data received: {total_size_str}")
        else:
            assert direction == DataCategory.SEND, "Invalid data category"
            self.log_and_print(f"Sent {size_str} of data. Total data sent: {total_size_str}")

    def ReceiveGradients(self, request_iterator, context):
        start_time = time.time()  # Start timing the receive operation
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(request.gradient_chunk)
        end_time = time.time()  # End timing the receive operation
        self.log_and_print(f"Time taken to receive gradients: {end_time - start_time:.2f} seconds")    
        
        buffer.seek(0)
        data = torch.load(buffer, weights_only=False)
        grads = data['grads']
        big_steps = data['big_steps']
        worker_model_version = data['model_version']

        with self.grad_condition:
            while self.phase != Phase.RECEIVING:
                self.grad_condition.wait()

            data_size = buffer.getbuffer().nbytes
            self.total_data_received += data_size
            self.log_data_size(data_size, DataCategory.RECEIVE)

            if worker_model_version != self.latest_model_version:
                self.log_and_print(f"Received outdated gradients (version {worker_model_version}). Current version: {self.latest_model_version}. Discarding.")
            else:
                if self.accumulated_grads is None:
                    self.accumulated_grads = [g.float().clone() for g in grads]  # Convert to float32
                else:
                    for acc_grad, grad in zip(self.accumulated_grads, grads):
                        acc_grad += grad.float()  # Convert to float32 before adding
                self.total_aggregated_worker_num += 1

            self.total_big_steps += big_steps
            self.curr_update_size += 1
            self.log_and_print(f"Received gradients (version {worker_model_version}) from worker. Current update size: {self.curr_update_size}/{self.batch_update_size}. Big steps: {big_steps}")

            if self.curr_update_size >= self.batch_update_size:
                # Assert that the number of accumulated gradients matches the number of model parameters
                assert len(list(self.model.parameters())) == len(self.accumulated_grads), \
                    "Mismatch between number of model parameters and accumulated gradients"
                
                # Average the gradients based on the number of workers that have sent gradients
                self.log_and_print(f"Averaging gradients based on {self.total_aggregated_worker_num} workers")
                for grad in self.accumulated_grads:
                    grad /= self.total_aggregated_worker_num
                
                # Apply gradients to the model; We do not average the gradients here
                for param, grad in zip(self.model.parameters(), self.accumulated_grads):
                    assert param.shape == grad.shape, \
                        f"Shape mismatch: param {param.shape}, grad {grad.shape}"
                    param.grad = grad

                # Step the optimizer
                self.optimizer.step()
                self.optimizer.zero_grad()

                self.phase = Phase.SENDING
                self.log_and_print(f"All gradients received and applied. Total big steps: {self.total_big_steps}. Switching to SENDING phase.")

                self.latest_model_state = copy.deepcopy(self.model.state_dict())
                self.latest_model_version += 1
                self.grad_condition.notify_all()
        
        return parameter_server_pb2.EmptyResponse()

    def NotifyParametersReceived(self, request, context):
        with self.grad_condition:
            self.curr_update_size -= 1
            self.log_and_print(f"Notified that parameters (version {self.latest_model_version}) were received. Remaining updates: {self.curr_update_size}")

            if self.curr_update_size == 0:
                self.accumulated_grads = None
                self.total_big_steps = 0
                self.total_aggregated_worker_num = 0
                self.phase = Phase.RECEIVING
                self.log_and_print(f"All parameters sent and received. Switching back to RECEIVING phase. Time since last sync: {time.time() - self.last_sync_time:.2f}s")
                self.last_sync_time = time.time()
                self.grad_condition.notify_all()

        return parameter_server_pb2.EmptyResponse()

    def NotifyModelStateReceived(self, request, context):
        with self.lock:
            self.log_and_print(f"Notified that latest model state (version {self.latest_model_version}) was received by a restarted worker.")
        return parameter_server_pb2.EmptyResponse()

    def NotifyInitialModelReceived(self, request, context):
        with self.init_condition:
            self.init_send_counter -= 1
            self.log_and_print(f"Notified that initial model (version {self.latest_model_version}) was received by a worker. Remaining workers: {self.init_send_counter}")

            if self.init_send_counter == 0:
                self.phase = Phase.RECEIVING
                self.log_and_print("All initial models sent and received. Switching to RECEIVING phase.")
                assert self.last_sync_time is None, "Last sync time should be None"
                self.last_sync_time = time.time()
                self.init_condition.notify_all()
                self.grad_condition.notify_all()

        return parameter_server_pb2.EmptyResponse()

    def SendUpdatedParameters(self, request, context):
        with self.grad_condition:
            while self.phase != Phase.SENDING:
                self.grad_condition.wait()

            buffer = io.BytesIO()
            torch.save({
                'model_state': {k: v.to(self.dtype) for k, v in self.model.state_dict().items()},
                'version': self.latest_model_version
            }, buffer)
            serialized_state = buffer.getvalue()
            data_size = buffer.getbuffer().nbytes

        start_time = time.time()
        for i in range(0, len(serialized_state), self.chunk_size):
            chunk = serialized_state[i:i + self.chunk_size]
            yield parameter_server_pb2.ParameterResponse(parameter_chunk=chunk)
        end_time = time.time()
        self.log_and_print(f"Time taken to send updated parameters: {end_time - start_time:.2f} seconds")

        with self.grad_condition:
            self.total_data_sent += data_size
            self.log_data_size(data_size, DataCategory.SEND)
            self.log_and_print(f"Sent updated parameters (version {self.latest_model_version}). Waiting for client notification.")

    def ReceiveInitialModel(self, request_iterator, context):
        with self.init_condition:
            assert self.phase == Phase.INIT_RECEIVING, "Parameter Server is not in INIT_RECEIVING phase"

            start_time = time.time()
            buffer = io.BytesIO()
            for request in request_iterator:
                buffer.write(request.model_chunk)
            end_time = time.time()
            self.log_and_print(f"Time taken to receive initial model: {end_time - start_time:.2f} seconds")

            buffer.seek(0)
            self.model = torch.load(buffer, map_location='cpu', weights_only=False)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)   # We are simply applying the gradients directly to the model

            data_size = buffer.getbuffer().nbytes
            self.total_data_received += data_size
            self.log_data_size(data_size, DataCategory.RECEIVE)
            self.latest_model_state = copy.deepcopy(self.model.state_dict())
            self.latest_model_version += 1
            self.log_and_print("Received initial model and initialized optimizer on Parameter Server")
            
            if self.batch_update_size == 1:
                self.phase = Phase.RECEIVING
                self.log_and_print("Single worker detected. Skipping INIT_SENDING phase and switching directly to RECEIVING phase.")
                self.last_sync_time = time.time()
                self.grad_condition.notify_all()
            else:
                self.phase = Phase.INIT_SENDING
                self.log_and_print("Switching to INIT_SENDING phase.")
            
            self.init_condition.notify_all()

        return parameter_server_pb2.EmptyResponse()

    def SendInitialModel(self, request, context):
        with self.init_condition:
            while self.phase != Phase.INIT_SENDING:
                self.init_condition.wait()

            if self.model is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "Initial model not set")
            
            buffer = io.BytesIO()
            torch.save({
                'model': self.model,
                'version': self.latest_model_version
            }, buffer)
            serialized_model = buffer.getvalue()
            data_size = buffer.getbuffer().nbytes

        start_time = time.time()
        for i in range(0, len(serialized_model), self.chunk_size):
            chunk = serialized_model[i:i + self.chunk_size]
            yield parameter_server_pb2.ModelResponse(model_chunk=chunk)
        end_time = time.time()
        self.log_and_print(f"Time taken to send initial model: {end_time - start_time:.2f} seconds")

        with self.init_condition:
            self.total_data_sent += data_size
            self.log_data_size(data_size, DataCategory.SEND)
            self.log_and_print(f"Sent initial model (version {self.latest_model_version}) to a worker. Waiting for client notification.")

    def GetLatestModelState(self, request, context):
        with self.lock:
            if self.latest_model_state is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "No model state available yet")
            
            buffer = io.BytesIO()
            torch.save({
                'model_state': self.latest_model_state,
                'version': self.latest_model_version
            }, buffer)
            serialized_state = buffer.getvalue()
            data_size = buffer.getbuffer().nbytes

        start_time = time.time()
        for i in range(0, len(serialized_state), self.chunk_size):
            chunk = serialized_state[i:i + self.chunk_size]
            yield parameter_server_pb2.ModelStateResponse(state_chunk=chunk)
        end_time = time.time()

        self.log_and_print(f"Time taken to send latest model state: {end_time - start_time:.2f} seconds")
        with self.lock:
            self.total_data_sent += data_size
        self.log_data_size(data_size, DataCategory.SEND)
        self.log_and_print(f"Sent latest model state (version {self.latest_model_version}) to a restarted worker. Waiting for client notification.")

    def CheckSyncStatus(self, request, context):
        with self.grad_condition:
            while self.phase != Phase.RECEIVING:
                self.grad_condition.wait()  # Wait for the RECEIVING phase to start
            current_time = time.time()
            should_sync = (current_time - self.last_sync_time) >= self.sync_interval
        return parameter_server_pb2.SyncStatusResponse(should_sync=should_sync)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--sync_interval', type=int, default=60, help='Synchronization interval in seconds.')
    parser.add_argument('--log_folder', type=str, default='ps_logs', help='Folder to store log files.')
    parser.add_argument('--use_low_precision', action='store_true', help='Use low precision (BF16) for gradient and parameter communication.')
    args = parser.parse_args()
    return args

def serve(rpc_master_port, rpc_num_workers, sync_interval, log_folder, use_low_precision):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=rpc_num_workers))
    parameter_server = ParameterServer(rpc_num_workers, sync_interval, log_folder, use_low_precision)
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(parameter_server, server)
    server.add_insecure_port(f'[::]:{rpc_master_port}')
    parameter_server.log_and_print(f"Parameter server starting on [::]:{rpc_master_port}")
    server.start()
    server.wait_for_termination()

def main():
    args = parse_arguments()
    args.log_folder = args.log_folder + "-" + str(args.rpc_master_port)
    serve(args.rpc_master_port, args.rpc_num_workers, args.sync_interval, args.log_folder, args.use_low_precision)

if __name__ == "__main__":
    main()