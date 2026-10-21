import threading
import argparse
import time
import os
import sys
import logging
import copy

import torch
import torch.distributed as dist

import grpc
from concurrent import futures
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from shared.config import GRPC_CHUNK_SIZE

from server import multi_ps

from shared.compression import PAYLOAD_COMPRESSION_MODES, QUANTIZATION_MODES, PayloadCodec
from shared.compression.compression import raw_tensor_bytes

from enum import Enum, auto


class Phase(Enum):
    INIT_RECEIVING = auto()
    INIT_SENDING = auto()
    RECEIVING = auto()
    SENDING = auto()
    ALLREDUCE_SYNC = auto()

class DataCategory(Enum):
    SEND = auto()
    RECEIVE = auto()

class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, num_workers, sync_interval, log_folder, use_low_precision=False,
                 # New parameters for PyTorch distributed all-reduce
                 ps_rank=0,  # Rank of this PS in distributed group (0, 1, 2, ...)
                 num_ps=1,   # Total number of PSs in the system
                 ps_sync_interval=1,  # Sync every N client-PS rounds
                 master_addr='localhost',  # Master node for distributed setup
                 master_port=29500,  # Port for distributed communication
                 payload_compression='off',  # shared/compression: off | quant | quant_huffman
                 quantization_mode='minmax_uint16',  # minmax_uint8 | minmax_uint16
                 telemetry=None,  # client.utils.telemetry.PSRoundStats (--enable_stats_upload) or None
                 round_timeout=0.0):  # seconds from a round's first upload to its forced aggregation (0 = off)
        self.lock = threading.Lock()
        self.telemetry = telemetry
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

        # Round timeout (--round_timeout, issue #40): a timer armed by the first upload of a round
        # aggregates the uploads that arrived when it expires. _round_token identifies the armed timer;
        # completing a round bumps it, so a timer that fires late finds a different token and does nothing.
        self.round_timeout = float(round_timeout or 0.0)
        self._round_timer = None
        self._round_token = 0
        # Uploads that joined the round being sent (fresh and stale); the acknowledgements to expect
        self._round_participants = num_workers

        # Tracking training statistics
        self.total_big_steps = 0
        self.total_aggregated_worker_num = 0

        # Tracking data transfer statistics
        self.total_data_received = 0
        self.total_data_sent = 0

        # Fault tolerance
        self.latest_model_state = None
        self.latest_model_version = -1

        # Distributed PS parameters
        self.ps_rank = ps_rank
        self.num_ps = num_ps
        self.ps_sync_interval = ps_sync_interval
        self.master_addr = master_addr
        self.master_port = master_port
        self.enable_ps_allreduce = (num_ps >= 2)  # Auto-enable if multiple PSs
        self.client_ps_round_counter = 0  # Count client-PS sync rounds

        # Set up logging
        self.setup_logger(log_folder)
        self.log_and_print(f"Parameter Server initialized with {num_workers} workers and {sync_interval}s sync interval")
        if self.enable_ps_allreduce:
            self.log_and_print(f"Multi-PS setup: rank {ps_rank}/{num_ps}, sync interval: {ps_sync_interval}")
        if self.round_timeout > 0:
            self.log_and_print(f"Round timeout: {self.round_timeout:g}s from the first upload of a round")
            if self.telemetry is not None:
                self.telemetry.report_stale = True

        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32

        # Payload compression of the per-round exchange (ReceiveGradients / SendUpdatedParameters)
        self.codec = PayloadCodec(payload_compression, quantization_mode)
        if self.codec.enabled:
            self.log_and_print(f"Payload compression: {self.codec.describe()}")

        # Initialize PyTorch distributed if multiple PSs
        if self.enable_ps_allreduce:
            self.setup_pytorch_distributed()

        # Adjust initial send counter for non-zero PS ranks: all workers need to receive
        if self.enable_ps_allreduce and self.ps_rank != 0:
            self.init_send_counter = num_workers

        # For non-zero PS ranks, start a background listener to receive initial model from PS0
        if self.enable_ps_allreduce and self.ps_rank != 0:
            listener_thread = threading.Thread(target=self._receive_initial_model_from_ps0, daemon=True)
            listener_thread.start()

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

    # Multi-PS all-reduce: thin delegates to server/multi_ps.py (the servicer keeps the phase
    # machine, the counters and the log lines)
    def setup_pytorch_distributed(self):
        """Initialize PyTorch distributed process group for PS all-reduce"""
        multi_ps.setup_pytorch_distributed(self.ps_rank, self.num_ps, self.master_addr, self.master_port)
        self.log_and_print(f"PS rank {self.ps_rank} initialized distributed group (world_size={self.num_ps})")

    def perform_model_allreduce(self):
        """Perform all-reduce on model parameters using PyTorch distributed"""
        # Note: phase already set to ALLREDUCE_SYNC by caller
        multi_ps.perform_model_allreduce(
            self.model, self.num_ps,
            after_barrier=lambda: self.log_and_print(f"PS rank {self.ps_rank}: Starting model parameter all-reduce (round {self.client_ps_round_counter})"),
            after_allreduce=lambda: self.log_and_print(f"PS rank {self.ps_rank}: All-reduced model parameters"),
        )

    def cleanup_distributed(self):
        """Cleanup distributed process group"""
        if self.enable_ps_allreduce and dist.is_initialized():
            multi_ps.cleanup_distributed()
            self.log_and_print(f"PS rank {self.ps_rank}: Cleaned up distributed process group")

    def _receive_initial_model_from_ps0(self):
        """Non-zero PS ranks wait for PS0 to broadcast the initial model, then initialize locally and switch to INIT_SENDING."""
        try:
            self.log_and_print(f"PS rank {self.ps_rank}: Waiting to receive initial model from PS0 ...")
            stats = {}
            model = multi_ps.receive_initial_model_from_ps0(stats=stats)

            with self.init_condition:
                self.model = model
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)
                data_size = stats["bytes"]
                self.total_data_received += data_size
                self.log_data_size(data_size, DataCategory.RECEIVE)
                self.latest_model_state = copy.deepcopy(self.model.state_dict())
                self.latest_model_version += 1
                self.phase = Phase.INIT_SENDING
                self.log_and_print("Received initial model from PS0 via torch.distributed. Switching to INIT_SENDING phase.")
                self.init_condition.notify_all()
        except Exception as e:
            # Log any exception to help diagnose startup issues
            self.log_and_print(f"PS rank {self.ps_rank}: Error receiving initial model from PS0: {e}")

    def ReceiveGradients(self, request_iterator, context):
        start_time = time.time()  # Start timing the receive operation
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(request.gradient_chunk)
        end_time = time.time()  # End timing the receive operation
        self.log_and_print(f"Time taken to receive gradients: {end_time - start_time:.2f} seconds")    
        
        buffer.seek(0)
        if self.codec.enabled:
            grads, big_steps, worker_model_version, stats = self.codec.decode_gradients(buffer)
            self.log_and_print(stats.decode_line("gradients"))
        else:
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
            if self.telemetry is not None:
                # uncompressed size of a compressed update: its tensors at the wire dtype (numel * element
                # size, the client's CompressionStats.ratio denominator too)
                raw = raw_tensor_bytes(grads, self.dtype) if self.codec.enabled else None
                self.telemetry.received(data_size, raw)

            first_of_round = self.curr_update_size == 0
            if worker_model_version != self.latest_model_version:
                self.log_and_print(f"Received outdated gradients (version {worker_model_version}). Current version: {self.latest_model_version}. Discarding.")
                self.log_and_print(f"Round {self.client_ps_round_counter + 1}: discarded stale update from worker {context.peer()} "
                                   f"(version {worker_model_version} < {self.latest_model_version})")
                if self.telemetry is not None:
                    self.telemetry.stale()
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
                self._complete_round(timed_out=False)
            elif first_of_round and self.round_timeout > 0:
                self._arm_round_timer()

        return parameter_server_pb2.EmptyResponse()

    # ---- round completion and the round timeout (--round_timeout)
    def _arm_round_timer(self):
        """Called under the lock by the first upload of a round (round timeout on)."""
        self._round_token += 1
        timer = threading.Timer(self.round_timeout, self._on_round_timeout, args=(self._round_token,))
        timer.daemon = True
        self._round_timer = timer
        timer.start()

    def _cancel_round_timer(self):
        if self._round_timer is not None:
            self._round_timer.cancel()
            self._round_timer = None
        self._round_token += 1   # a timer already firing finds another token and returns

    def _on_round_timeout(self, token):
        with self.grad_condition:
            if token != self._round_token or self.phase != Phase.RECEIVING or self.curr_update_size == 0:
                return
            self._round_timer = None
            self._complete_round(timed_out=True)

    def _complete_round(self, timed_out):
        """Aggregate the round (called under the lock in RECEIVING): by the upload that completes it, or by the
        round timer with the uploads that arrived (at least one). Switches to SENDING."""
        self._cancel_round_timer()
        self._round_participants = self.curr_update_size
        if timed_out:
            self.log_and_print(f"Round {self.client_ps_round_counter + 1}: aggregated {self.total_aggregated_worker_num}/"
                               f"{self.batch_update_size} workers after timeout")
        if self.total_aggregated_worker_num == 0:
            # only stale uploads: nothing to apply; their senders get the current parameters
            self.log_and_print(f"Round {self.client_ps_round_counter + 1}: no update of the current version among "
                               f"{self.curr_update_size} upload(s); serving the current parameters (version "
                               f"{self.latest_model_version}) without a model update. Switching to SENDING phase.")
            self.phase = Phase.SENDING
            if self.telemetry is not None:
                self.telemetry.aggregated(0, 0.0)
            self.grad_condition.notify_all()
            return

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
        self.log_and_print(f"All gradients received and applied. Total big steps: {self.total_big_steps}. Switching to SENDING phase.")

        # Increment round counter after local model update
        self.client_ps_round_counter += 1

        # Check if it's time for PS-to-PS sync
        if (self.enable_ps_allreduce and 
            self.client_ps_round_counter % self.ps_sync_interval == 0):
            # Phase transition: RECEIVING → ALLREDUCE_SYNC → SENDING
            self.phase = Phase.ALLREDUCE_SYNC
            self.log_and_print(f"Round {self.client_ps_round_counter}: triggering PS all-reduce sync.")
            all_reduce_start_time = time.time()
            self.perform_model_allreduce()
            all_reduce_end_time = time.time()
            self.phase = Phase.SENDING
            self.log_and_print(f"PS all-reduce sync complete. Time taken: {all_reduce_end_time - all_reduce_start_time:.2f} seconds. Switching to SENDING phase.")
            if self.telemetry is not None:
                self.telemetry.aggregated(self.total_aggregated_worker_num,
                                          all_reduce_end_time - all_reduce_start_time)
        else:
            # Normal path: RECEIVING → SENDING
            self.phase = Phase.SENDING
            self.log_and_print(f"Round {self.client_ps_round_counter}: local update only. Switching to SENDING phase.")
            if self.telemetry is not None:
                self.telemetry.aggregated(self.total_aggregated_worker_num, 0.0)

        self.latest_model_state = copy.deepcopy(self.model.state_dict())
        self.latest_model_version += 1
        self.grad_condition.notify_all()

    def NotifyParametersReceived(self, request, context):
        with self.grad_condition:
            self.curr_update_size -= 1
            self.log_and_print(f"Notified that parameters (version {self.latest_model_version}) were received. Remaining updates: {self.curr_update_size}")

            if self.telemetry is not None:
                self.telemetry.notified(self._round_participants)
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

            if self.codec.enabled:
                buffer, stats = self.codec.encode_state(self.model.state_dict(), self.latest_model_version, self.dtype)
                self.log_and_print(stats.encode_line("parameters"))
            else:
                buffer = io.BytesIO()
                torch.save({
                    'model_state': {k: v.to(self.dtype) for k, v in self.model.state_dict().items()},
                    'version': self.latest_model_version
                }, buffer)
            serialized_state = buffer.getvalue()
            data_size = buffer.getbuffer().nbytes
            if self.telemetry is not None:
                self.telemetry.sent(data_size)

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

            # Enforce single-PS origin: only PS rank 0 accepts initial model uploads from clients
            if self.enable_ps_allreduce:
                assert self.ps_rank == 0, "Only PS rank 0 accepts initial model. This PS will receive it via torch.distributed broadcast."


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
            
            # If multi-PS, broadcast the serialized initial model to other PS ranks using torch.distributed
            if self.enable_ps_allreduce and self.ps_rank == 0 and self.num_ps > 1:
                try:
                    serialized_model_bytes = buffer.getvalue()
                    self.log_and_print(f"PS rank 0: Broadcasting initial model ({len(serialized_model_bytes)/(1024*1024):.2f} MB) to other PS ranks ...")
                    dist.broadcast_object_list([serialized_model_bytes], src=0)
                    self.log_and_print("PS rank 0: Broadcast of initial model to other PS ranks completed.")
                except Exception as e:
                    self.log_and_print(f"PS rank 0: Failed to broadcast initial model to other PS ranks: {e}")
            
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

    def NegotiateInitialUpload(self, request, context):
        # Only allow initial model upload from worker 0 to PS rank 0
        allowed = (self.ps_rank == 0) and (request.worker_rank == 0)
        return parameter_server_pb2.NegotiationResponse(allowed=allowed)

# Multi-PS all-reduce is pretraining-only infrastructure: these flags are accepted only with
# --task_type pretrain (finetuning tasks decide their own aggregation strategy).
# --task_type finetune starts the finetuning PS (server/ravan_ps.py: named pseudo-gradients for
# lora / hybrid_lora, RAVAN states for ravan); --sync_mode and --adaptation belong to it.
FINETUNE_ONLY = ('sync_mode', 'adaptation')
MULTI_PS_DEFAULTS = {
    'ps_rank': 0,
    'num_ps': 1,
    'ps_sync_interval': 1,
    'dist_master_addr': 'localhost',
    'dist_master_port': 29500,
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server.')
    parser.add_argument('--sync_seconds', '--sync_interval', dest='sync_interval', type=int, default=60, metavar='SECONDS',
                        help="Wall-clock seconds between synchronizations of clients in --sync_mode async (default 60; the "
                             "paper's interval T): CheckSyncStatus answers yes once this much time has passed since the last "
                             "sync. Clients in --sync_mode sync count big steps instead (client --sync_steps) and do not use "
                             "it. --sync_interval is the old name of this option and still works.")
    parser.add_argument('--round_timeout', type=float, default=0.0, metavar='SECONDS',
                        help="Round timeout (the paper's straggler timeout at the PS; default 0 = off: a round waits for every "
                             "one of --rpc_num_workers uploads). When on, a timer starts at the first upload of a round; when "
                             "it expires the PS aggregates the uploads that arrived, advances the model version and sends the "
                             "new parameters. An upload based on an older model version (a straggler's) is discarded with a "
                             "log line and its sender gets the parameters of the round it joined; telemetry counts it in "
                             "stale_updates. Pretraining: single PS only (refused with --num_ps > 1). Finetuning: needs "
                             "--sync_mode sync.")
    parser.add_argument('--log_folder', type=str, default='runs_ps', help='Parent folder of the PS logs; the log goes to <log_folder>/<rpc_master_port>/parameter_server.log.')
    parser.add_argument('--use_low_precision', action='store_true', help='Use low precision (BF16) for gradient and parameter communication.')
    parser.add_argument('--payload_compression', choices=list(PAYLOAD_COMPRESSION_MODES), default='off',
                        help='Compression of the per-round payloads (gradients in, parameters out); the clients must use the same '
                             'setting. off (default): torch.save payloads; quant: min-max quantisation; quant_huffman: quantisation + Huffman coding.')
    parser.add_argument('--quantization_mode', choices=list(QUANTIZATION_MODES), default='minmax_uint16',
                        help='Quantisation of --payload_compression quant / quant_huffman (default minmax_uint16).')
    parser.add_argument('--enable_stats_upload', action='store_true',
                        help='Write the per-round PS telemetry (contract v2.1, role ps: round, aggregated_workers, bytes_in, '
                             'bytes_out, allreduce_ms, comp_ratio, stale_updates; docs/telemetry.md) to InfluxDB (GDLT_INFLUX_URL/ORG/TOKEN/BUCKET, fallback VIS_INFLUX_*). '
                             'Site tag: GDLT_SITE (default the hostname).')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Run tag of the PS telemetry: the clients\' base run name (without --run_name_suffix). Default: '
                             'GDLT_RUN_NAME, else ps-<port>.')
    parser.add_argument('--task_type', type=str, choices=['pretrain', 'finetune'], default='pretrain',
                        help='Task type of the clients (default: pretrain). The multi-PS flags (--num_ps, --ps_rank, --ps_sync_interval, '
                             '--dist_master_addr, --dist_master_port) are accepted only with pretrain: multi-PS all-reduce is '
                             'pretraining-only infrastructure; finetuning tasks decide their own aggregation strategy.')
    # Finetuning PS arguments (--task_type finetune only)
    parser.add_argument('--sync_mode', type=str, choices=['async', 'sync'], default=None,
                        help="Finetuning PS only (default async): 'async' = clients poll CheckSyncStatus (time-based, "
                             "--sync_seconds); 'sync' = clients sync every N big steps (client --sync_mode sync --sync_steps N) "
                             "and the PS answers an update request only after the round is aggregated.")
    parser.add_argument('--adaptation', type=str, choices=['lora', 'ravan', 'hybrid_lora'], default=None,
                        help='Finetuning PS only, informational: the adapter of the clients (logged). The finetuning PS '
                             'serves named pseudo-gradients (lora, hybrid_lora) and RAVAN states (ravan).')
    # Distributed PS arguments (pretraining only; defaults in MULTI_PS_DEFAULTS, None = not given)
    parser.add_argument('--ps_rank', type=int, default=None, help='Rank of this PS in distributed group (0, 1, 2, ...)')
    parser.add_argument('--num_ps', type=int, default=None, help='Total number of PSs in the system')
    parser.add_argument('--ps_sync_interval', type=int, default=None, help='Perform PS all-reduce every N client-PS rounds')
    parser.add_argument('--dist_master_addr', type=str, default=None, help='Master address for PyTorch distributed')
    parser.add_argument('--dist_master_port', type=int, default=None, help='Master port for PyTorch distributed')
    args = parser.parse_args()
    given = [f"--{name}" for name in MULTI_PS_DEFAULTS if getattr(args, name) is not None]
    if given and args.task_type != 'pretrain':
        parser.error(f"{', '.join(given)}: the multi-PS flags are accepted only with --task_type pretrain "
                     f"(got --task_type {args.task_type}). Multi-PS all-reduce is pretraining-only infrastructure; "
                     f"finetuning tasks decide their own aggregation strategy.")
    if args.task_type == 'finetune' and args.payload_compression != 'off':
        parser.error("--payload_compression: the finetuning PS (--task_type finetune) does not compress payloads (v1)")
    given_ft = [f"--{name}" for name in FINETUNE_ONLY if getattr(args, name) is not None]
    if given_ft and args.task_type != 'finetune':
        parser.error(f"{', '.join(given_ft)}: accepted only with --task_type finetune (got --task_type {args.task_type}).")
    for name, default in MULTI_PS_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.sync_mode is None:
        args.sync_mode = 'async'
    if args.round_timeout < 0:
        parser.error(f"--round_timeout: must be >= 0 seconds (got {args.round_timeout:g}); 0 turns it off")
    if args.round_timeout > 0 and args.num_ps > 1:
        parser.error("--round_timeout: not supported with --num_ps > 1 (the parameter servers all-reduce after the same "
                     "number of rounds, and timed-out rounds would make their round counts differ)")
    if args.round_timeout > 0 and args.task_type == 'finetune' and args.sync_mode != 'sync':
        parser.error("--round_timeout: the finetuning PS needs --sync_mode sync (in async mode it answers update "
                     "requests without waiting for a round)")
    return args

def serve(rpc_master_port, rpc_num_workers, sync_interval, log_folder, use_low_precision,
          ps_rank=0, num_ps=1, ps_sync_interval=1, master_addr='localhost', master_port=29500,
          payload_compression='off', quantization_mode='minmax_uint16', telemetry=None, round_timeout=0.0):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=rpc_num_workers))
    parameter_server = ParameterServer(rpc_num_workers, sync_interval, log_folder, use_low_precision,
                                       ps_rank, num_ps, ps_sync_interval, master_addr, master_port,
                                       payload_compression=payload_compression, quantization_mode=quantization_mode,
                                       telemetry=telemetry, round_timeout=round_timeout)
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(parameter_server, server)
    server.add_insecure_port(f'[::]:{rpc_master_port}')
    parameter_server.log_and_print(f"Parameter server starting on [::]:{rpc_master_port}")
    
    # Set up cleanup handler for distributed
    try:
        server.start()
        server.wait_for_termination()
    finally:
        parameter_server.cleanup_distributed()
        if telemetry is not None:
            telemetry.close()

def main():
    args = parse_arguments()
    args.log_folder = os.path.join(args.log_folder, str(args.rpc_master_port))
    telemetry = None
    if args.enable_stats_upload:
        from client.utils.telemetry import ps_exporter_from_args
        telemetry = ps_exporter_from_args(args, args.task_type,
                                          args.adaptation if args.task_type == 'finetune' else 'none')
    if args.task_type == 'finetune':
        from server.ravan_ps import serve_finetune
        serve_finetune(args.rpc_master_port, args.rpc_num_workers, args.sync_interval, args.log_folder,
                       args.use_low_precision, sync_mode=args.sync_mode, adaptation=args.adaptation,
                       telemetry=telemetry, round_timeout=args.round_timeout)
        return
    serve(args.rpc_master_port, args.rpc_num_workers, args.sync_interval, args.log_folder, args.use_low_precision,
          args.ps_rank, args.num_ps, args.ps_sync_interval, args.dist_master_addr, args.dist_master_port,
          payload_compression=args.payload_compression, quantization_mode=args.quantization_mode,
          telemetry=telemetry, round_timeout=args.round_timeout)

if __name__ == "__main__":
    main()