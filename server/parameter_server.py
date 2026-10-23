"""Parameter server of both task types: ``python -m server.parameter_server --task_type pretrain | finetune``.

One gRPC servicer, ``ParameterServer``, implements every RPC of the ``ParameterServer`` service once: the
logger and log format, data-size accounting, the PS telemetry hooks (``client.utils.telemetry.PSRoundStats``),
the model version, the initial-model handshake (``NegotiateInitialUpload``, ``ReceiveInitialModel``,
``SendInitialModel``, ``Notify*``), ``GetLatestModelState``, chunked streaming, the round timer
(``--round_timeout``) and the stale-update discard, the CLI and ``serve()``.

The steps that differ between the task types are the hooks of a round strategy, one class per task type in
this file, held by the servicer as ``self.rounds``:

==================  ==========================================  =============================================
step                ``PretrainRounds`` (``pretrain``)            ``FinetuneRounds`` (``finetune``)
==================  ==========================================  =============================================
uploads             dense pseudo-gradients, torch.save or        named pseudo-gradients (lora, hybrid_lora) and
                    ``PayloadCodec`` (payload compression)       RAVAN states (ravan), torch.save
aggregation         mean over the fresh uploads, SGD lr 1.0 on   mean per named parameter subtracted from the
                    the model; every ``--ps_sync_interval``      global state (lora, hybrid_lora); mean of the
                    rounds a multi-PS all-reduce                 RAVAN products ``s_i * R_i`` (ravan)
                    (``server/multi_ps.py``)
round control       phase machine (INIT_RECEIVING, INIT_SENDING, version counter; ``--sync_mode sync``: an
                    RECEIVING, SENDING, ALLREDUCE_SYNC) driven   update request waits for the round's
                    by the ``Notify*`` acknowledgements;         aggregation; ``async``: answered at once, the
                    ``CheckSyncStatus`` after ``--sync_seconds`` clients poll ``CheckSyncStatus``
stale upload        not in the mean, still counted in the        ``sync`` mode: dropped; its sender gets the
                    round; its sender gets the round's result    current state (``async``: aggregated)
log                 every transfer with size and time            one line per upload and per aggregation, a
                    (``detailed_log``)                           statistics line every minute
==================  ==========================================  =============================================

The harness (``scripts/dev/equiv/trace.py``, ``checks.py``) parses the log lines of both paths; the goldens
fix which lines each path writes, so ``detailed_log`` keeps the finetuning log as quiet as it was.
"""
import argparse
import copy
import functools
import inspect
import io
import logging
import os
import sys
import threading
import time
from concurrent import futures
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Optional

import grpc
import torch
import torch.distributed as dist

import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
from shared.config import GRPC_CHUNK_SIZE
from shared.compression import PAYLOAD_COMPRESSION_MODES, QUANTIZATION_MODES, PayloadCodec
from shared.compression.compression import raw_tensor_bytes

from server import multi_ps

MB = 1024 * 1024


class Phase(Enum):
    INIT_RECEIVING = auto()
    INIT_SENDING = auto()
    RECEIVING = auto()
    SENDING = auto()
    ALLREDUCE_SYNC = auto()


class DataCategory(Enum):
    SEND = auto()
    RECEIVE = auto()


# Kinds of client uploads; each kind has its own round (a run uses one of them)
GRADIENTS = "gradients"     # ReceiveGradients -> SendUpdatedParameters (both task types)
RAVAN = "RAVAN state"       # ReceiveRavanState -> SendRavanUpdate (finetuning, adaptation ravan)
RESULT_NAME = {GRADIENTS: "updated parameters", RAVAN: "RAVAN update"}


@dataclass
class Upload:
    """One client upload, decoded by the round strategy."""
    kind: str                         # GRADIENTS or RAVAN
    version: int                      # the model version the sender's update is based on
    nbytes: int                       # payload size on the wire
    content: object                   # pretraining: list of tensors; finetuning: {parameter name: tensor}
    big_steps: int = 0
    raw_bytes: Optional[int] = None   # uncompressed size of a compressed payload (telemetry comp_ratio)


def aggregate_ravan_states(ravan_states: list) -> Dict[str, torch.Tensor]:
    """Mean of the RAVAN products ``s_i * R_i`` of every ``lora_R_`` parameter over the states that have it."""
    if not ravan_states:
        return {}

    valid_states = [state for state in ravan_states if state]
    if not valid_states:
        return {}

    aggregated_state = {}

    # Get all H parameter names from all states
    all_param_names = set()
    for state in valid_states:
        all_param_names.update(state.keys())

    for param_name in all_param_names:
        if 'lora_R_' not in param_name:
            continue  # Skip non-R parameters

        # Collect s_i * H_i products from all clients
        param_products = []

        for state in valid_states:
            if param_name in state:
                product = state[param_name]
                if product is not None and isinstance(product, torch.Tensor):
                    param_products.append(product)

        if param_products:
            # Average the products: mean(s_i * H_i)
            averaged_product = torch.stack(param_products).mean(dim=0)

            # Store as H parameter (scaling will be reset to 1.0 in load function)
            aggregated_state[param_name] = averaged_product

    return aggregated_state


def _rpc(what):
    """Handler wrapper: an exception is logged as "Error <what>: ..." and answered with StatusCode.INTERNAL."""
    def wrap(method):
        if inspect.isgeneratorfunction(method):
            @functools.wraps(method)
            def streaming(self, request, context):
                try:
                    yield from method(self, request, context)
                except Exception as e:
                    self._rpc_failed(context, what, e)
            return streaming

        @functools.wraps(method)
        def unary(self, request, context):
            try:
                return method(self, request, context)
            except Exception as e:
                self._rpc_failed(context, what, e)
                return parameter_server_pb2.EmptyResponse()
        return unary
    return wrap


class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    """The servicer of both task types; ``self.rounds`` (``PretrainRounds`` or ``FinetuneRounds``) holds the
    task-specific round state and steps. Every RPC handler is written here, once."""

    def __init__(self, num_workers, sync_interval, log_folder, use_low_precision=False, task_type='pretrain',
                 telemetry=None, round_timeout=0.0, **task_options):
        self.task_type = task_type
        self.num_workers = num_workers
        self.sync_interval = sync_interval
        self.telemetry = telemetry    # client.utils.telemetry.PSRoundStats (--enable_stats_upload) or None

        self.lock = threading.Lock()
        self.init_condition = threading.Condition(self.lock)    # initial-model handshake
        self.round_condition = threading.Condition(self.lock)   # rounds

        # Model version: 0 once the initial model is in, +1 per aggregated round
        self.model_version = -1
        self.initial_model = None         # the model as worker 0 uploaded it (SendInitialModel)
        self.latest_model_state = None    # the state of model_version (GetLatestModelState)

        # Data transfer statistics (bytes)
        self.total_data_received = 0
        self.total_data_sent = 0

        # Round timeout (--round_timeout, issue #40): a timer armed by the first upload of a round
        # aggregates the uploads that arrived when it expires. _round_token identifies the armed timer;
        # completing a round bumps it, so a timer that fires late finds a different token and does nothing.
        self.round_timeout = float(round_timeout or 0.0)
        self._round_timer = None
        self._round_token = 0

        self.setup_logger(log_folder)
        self.log_and_print(f"Parameter Server initialized with {num_workers} workers and {sync_interval}s sync interval")
        if self.round_timeout > 0:
            self.log_and_print(f"Round timeout: {self.round_timeout:g}s from the first upload of a round")
            if self.telemetry is not None:
                self.telemetry.report_stale = True

        rounds_class = {'pretrain': PretrainRounds, 'finetune': FinetuneRounds}[task_type]
        self.rounds = rounds_class(self, use_low_precision=use_low_precision, **task_options)

    # ---- logging and accounting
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

    def _count_received(self, nbytes):
        """Under the lock: one received payload."""
        self.total_data_received += nbytes
        if self.rounds.detailed_log:
            self.log_data_size(nbytes, DataCategory.RECEIVE)

    def statistics(self):
        with self.lock:
            stats = {'task_type': self.task_type, 'model_version': self.model_version,
                     'total_data_received_mb': round(self.total_data_received / MB, 2),
                     'total_data_sent_mb': round(self.total_data_sent / MB, 2),
                     'has_global_model': self.latest_model_state is not None}
            stats.update(self.rounds.statistics())
            return stats

    # ---- errors
    def _rpc_failed(self, context, what, error):
        self.logger.error(f"Error {what}: {error}")
        context.set_code(grpc.StatusCode.INTERNAL)
        context.set_details(str(error))

    @staticmethod
    def _unavailable(context, details):
        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details(details)

    def _unimplemented(self, context, rpc):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details(f"{rpc}: not served with --task_type {self.task_type}")

    # ---- payload transfer
    def _read_stream(self, request_iterator, field, what):
        """Concatenate the chunks of a client stream: (buffer at position 0, size in bytes)."""
        start_time = time.time()
        buffer = io.BytesIO()
        for request in request_iterator:
            buffer.write(getattr(request, field))
        end_time = time.time()
        if self.rounds.detailed_log:
            self.log_and_print(f"Time taken to receive {what}: {end_time - start_time:.2f} seconds")
        buffer.seek(0)
        return buffer, buffer.getbuffer().nbytes

    @staticmethod
    def _serialize(obj):
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        return buffer.getvalue()

    def _stream(self, payload, response, field, what, sent_line):
        """Yield ``payload`` in chunks of the task's chunk size, then count it; with the detailed log, log the
        time, the size and ``sent_line`` (formatted with the current model version)."""
        chunk_size = self.rounds.chunk_size
        start_time = time.time()
        for i in range(0, len(payload), chunk_size):
            yield response(**{field: payload[i:i + chunk_size]})
        end_time = time.time()
        with self.lock:
            self.total_data_sent += len(payload)
            if self.rounds.detailed_log:
                self.log_and_print(f"Time taken to send {what}: {end_time - start_time:.2f} seconds")
                self.log_data_size(len(payload), DataCategory.SEND)
                self.log_and_print(sent_line.format(version=self.model_version))

    # ---- model version
    def _publish_version(self, state):
        """Under the lock: ``state`` is the model state of the next version."""
        self.latest_model_state = state
        self.model_version += 1

    def _accept_initial_model(self, model, nbytes):
        """Under the lock: the initial model (from worker 0, or from PS rank 0 on another PS rank)."""
        self._count_received(nbytes)
        self.initial_model = model
        self._publish_version(self.rounds.install_initial_model(model))

    # ==================== Initial model ====================

    def NegotiateInitialUpload(self, request, context):
        # Only worker 0 uploads the initial model, and only to PS rank 0
        allowed = (self.rounds.ps_rank == 0) and (request.worker_rank == 0)
        return parameter_server_pb2.NegotiationResponse(allowed=allowed)

    @_rpc("receiving initial model")
    def ReceiveInitialModel(self, request_iterator, context):
        buffer, nbytes = self._read_stream(request_iterator, 'model_chunk', "initial model")
        model = torch.load(buffer, map_location='cpu', weights_only=False)
        with self.init_condition:
            self.rounds.check_initial_upload()
            self._accept_initial_model(model, nbytes)
            self.rounds.initial_model_installed(buffer, nbytes)
            self.init_condition.notify_all()
        return parameter_server_pb2.EmptyResponse()

    @_rpc("sending initial model")
    def SendInitialModel(self, request, context):
        with self.init_condition:
            self.init_condition.wait_for(self.rounds.initial_model_ready, timeout=self.rounds.initial_model_wait)
            if self.initial_model is None:
                self._unavailable(context, "No initial model available")
                return
            payload = self._serialize({'model': self.initial_model, 'version': self.model_version})
        yield from self._stream(payload, parameter_server_pb2.ModelResponse, 'model_chunk', "initial model",
                                "Sent initial model (version {version}) to a worker. Waiting for client notification.")

    def NotifyInitialModelReceived(self, request, context):
        with self.init_condition:
            self.rounds.initial_model_acknowledged()
        return parameter_server_pb2.EmptyResponse()

    # ==================== Restarted workers ====================

    @_rpc("sending model state")
    def GetLatestModelState(self, request, context):
        with self.lock:
            if self.latest_model_state is None:
                self._unavailable(context, "No model state available")
                return
            payload = self._serialize({'model_state': self.latest_model_state, 'version': self.model_version})
        yield from self._stream(payload, parameter_server_pb2.ModelStateResponse, 'state_chunk', "latest model state",
                                "Sent latest model state (version {version}) to a restarted worker. "
                                "Waiting for client notification.")

    def NotifyModelStateReceived(self, request, context):
        with self.lock:
            self.log_and_print(f"Notified that latest model state (version {self.model_version}) was received by a restarted worker.")
        return parameter_server_pb2.EmptyResponse()

    # ==================== Rounds ====================

    def CheckSyncStatus(self, request, context):
        with self.round_condition:
            should_sync = self.rounds.should_sync()
        return parameter_server_pb2.SyncStatusResponse(should_sync=should_sync)

    @_rpc("receiving gradients")
    def ReceiveGradients(self, request_iterator, context):
        buffer, nbytes = self._read_stream(request_iterator, 'gradient_chunk', "gradients")
        self._accept_upload(self.rounds.decode_gradients(buffer, nbytes), context)
        return parameter_server_pb2.EmptyResponse()

    @_rpc("receiving RAVAN state")
    def ReceiveRavanState(self, request_iterator, context):
        if not self.rounds.serves_ravan:
            self._unimplemented(context, "ReceiveRavanState")
            return parameter_server_pb2.EmptyResponse()
        buffer, nbytes = self._read_stream(request_iterator, 'payload', "RAVAN state")
        self._accept_upload(self.rounds.decode_ravan_state(buffer, nbytes), context)
        return parameter_server_pb2.EmptyResponse()

    @_rpc("sending parameters")
    def SendUpdatedParameters(self, request, context):
        yield from self._send_round_result(GRADIENTS, context, parameter_server_pb2.ParameterResponse, 'parameter_chunk')

    @_rpc("sending RAVAN update")
    def SendRavanUpdate(self, request, context):
        if not self.rounds.serves_ravan:
            self._unimplemented(context, "SendRavanUpdate")
            return
        yield from self._send_round_result(RAVAN, context, parameter_server_pb2.RavanUpdateResponse, 'payload')

    def NotifyParametersReceived(self, request, context):
        with self.round_condition:
            self.rounds.parameters_acknowledged()
            if self.telemetry is not None:
                self.telemetry.notified(self.rounds.expected_acks())
        return parameter_server_pb2.EmptyResponse()

    def _accept_upload(self, upload, context):
        """One client upload into the round of its kind: accounting, telemetry, stale check, the strategy's
        accumulation, then the round's completion (every worker has sent) or the round timer (first upload)."""
        with self.round_condition:
            self.rounds.wait_for_uploads()
            self._count_received(upload.nbytes)
            if self.telemetry is not None:
                self.telemetry.received(upload.nbytes, upload.raw_bytes)
            first_of_round = self.rounds.pending(upload.kind) == 0
            stale = self._is_stale(upload, context)
            if not self.rounds.add_upload(upload, stale):
                return
            if self.rounds.pending(upload.kind) >= self.num_workers:
                self._complete_round(upload.kind, timed_out=False)
            elif first_of_round and self.round_timeout > 0:
                self._arm_round_timer(upload.kind)

    def _is_stale(self, upload, context):
        """Under the lock: True (logged, counted in telemetry) when the upload is based on an older model version
        than the current one and the strategy discards stale uploads; the strategy decides what it still does."""
        if not self.rounds.discards_stale or upload.version == self.model_version:
            return False
        if self.rounds.detailed_log:
            self.log_and_print(f"Received outdated {upload.kind} (version {upload.version}). "
                               f"Current version: {self.model_version}. Discarding.")
        self.log_and_print(f"Round {self.model_version + 1}: discarded stale update from worker {context.peer()} "
                           f"(version {upload.version} < {self.model_version})")
        if self.telemetry is not None:
            self.telemetry.stale()
        return True

    def _send_round_result(self, kind, context, response, field):
        with self.round_condition:
            self.rounds.wait_for_result(kind)
            payload = self.rounds.encode_result(kind)
            if payload is None:
                self._unavailable(context, f"No {RESULT_NAME[kind]} available")
                return
            if self.telemetry is not None:
                self.telemetry.sent(len(payload))
        yield from self._stream(payload, response, field, RESULT_NAME[kind],
                                "Sent updated parameters (version {version}). Waiting for client notification.")

    # ---- round completion and the round timeout (--round_timeout)
    def _arm_round_timer(self, kind):
        """Called under the lock by the first upload of a round (round timeout on)."""
        self._round_token += 1
        timer = threading.Timer(self.round_timeout, self._on_round_timeout, args=(self._round_token, kind))
        timer.daemon = True
        self._round_timer = timer
        timer.start()

    def _cancel_round_timer(self):
        if self._round_timer is not None:
            self._round_timer.cancel()
            self._round_timer = None
        self._round_token += 1   # a timer already firing finds another token and returns

    def _on_round_timeout(self, token, kind):
        with self.round_condition:
            if token != self._round_token or self.rounds.pending(kind) == 0:
                return
            self._round_timer = None
            self._complete_round(kind, timed_out=True)

    def _complete_round(self, kind, timed_out):
        """Under the lock: aggregate the round, by the upload that completes it or by the round timer with the
        uploads that arrived (at least one)."""
        self._cancel_round_timer()
        if timed_out:
            self.log_and_print(f"Round {self.model_version + 1}: aggregated {self.rounds.fresh(kind)}/"
                               f"{self.num_workers} workers after timeout")
        workers, allreduce_s = self.rounds.aggregate(kind)
        if self.telemetry is not None:
            self.telemetry.aggregated(workers, allreduce_s)
        self.round_condition.notify_all()


class PretrainRounds:
    """``--task_type pretrain``: dense pseudo-gradients (``PayloadCodec``), mean + SGD lr 1.0 on the model, the
    phase machine driven by the ``Notify*`` acknowledgements, multi-PS all-reduce (``server/multi_ps.py``)."""

    detailed_log = True        # log every transfer (size, time, "Sent ..." lines)
    discards_stale = True      # a stale upload is left out of the mean (it still counts in the round)
    serves_ravan = False
    chunk_size = GRPC_CHUNK_SIZE
    initial_model_wait = None  # SendInitialModel waits for the INIT_SENDING phase without a limit
    stats_interval = None      # no periodic statistics line

    def __init__(self, ps, use_low_precision=False,
                 ps_rank=0,  # Rank of this PS in distributed group (0, 1, 2, ...)
                 num_ps=1,   # Total number of PSs in the system
                 ps_sync_interval=1,  # Sync every N client-PS rounds
                 master_addr='localhost',  # Master node for distributed setup
                 master_port=29500,  # Port for distributed communication
                 payload_compression='off',  # shared/compression: off | quant | quant_huffman
                 quantization_mode='minmax_uint16'):  # minmax_uint8 | minmax_uint16
        self.ps = ps
        self.log = ps.log_and_print
        self.phase = Phase.INIT_RECEIVING
        self.model = None
        self.optimizer = None
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.total_big_steps = 0
        self.total_aggregated_worker_num = 0
        self.round_participants = ps.num_workers   # uploads of the round being sent (the acknowledgements to expect)
        self.init_send_counter = ps.num_workers - 1
        self.last_sync_time = None

        # Distributed PS parameters
        self.ps_rank = ps_rank
        self.num_ps = num_ps
        self.ps_sync_interval = ps_sync_interval
        self.master_addr = master_addr
        self.master_port = master_port
        self.enable_ps_allreduce = (num_ps >= 2)  # Auto-enable if multiple PSs
        self.client_ps_round_counter = 0  # Count client-PS sync rounds
        if self.enable_ps_allreduce:
            self.log(f"Multi-PS setup: rank {ps_rank}/{num_ps}, sync interval: {ps_sync_interval}")

        self.dtype = torch.bfloat16 if use_low_precision else torch.float32

        # Payload compression of the per-round exchange (ReceiveGradients / SendUpdatedParameters)
        self.codec = PayloadCodec(payload_compression, quantization_mode)
        if self.codec.enabled:
            self.log(f"Payload compression: {self.codec.describe()}")

        if self.enable_ps_allreduce:
            self.setup_pytorch_distributed()
            if self.ps_rank != 0:
                # all workers download the initial model, which arrives from PS rank 0
                self.init_send_counter = ps.num_workers
                listener_thread = threading.Thread(target=self._receive_initial_model_from_ps0, daemon=True)
                listener_thread.start()

    @staticmethod
    def rpc_threads(num_workers):
        return num_workers

    def statistics(self):
        return {'phase': self.phase.name, 'round': self.client_ps_round_counter}

    # ---- multi-PS all-reduce: thin delegates to server/multi_ps.py (pretraining only)
    def setup_pytorch_distributed(self):
        """Initialize PyTorch distributed process group for PS all-reduce"""
        multi_ps.setup_pytorch_distributed(self.ps_rank, self.num_ps, self.master_addr, self.master_port)
        self.log(f"PS rank {self.ps_rank} initialized distributed group (world_size={self.num_ps})")

    def perform_model_allreduce(self):
        """Perform all-reduce on model parameters using PyTorch distributed"""
        # Note: phase already set to ALLREDUCE_SYNC by caller
        multi_ps.perform_model_allreduce(
            self.model, self.num_ps,
            after_barrier=lambda: self.log(f"PS rank {self.ps_rank}: Starting model parameter all-reduce (round {self.client_ps_round_counter})"),
            after_allreduce=lambda: self.log(f"PS rank {self.ps_rank}: All-reduced model parameters"),
        )

    def cleanup(self):
        """Cleanup distributed process group"""
        if self.enable_ps_allreduce and dist.is_initialized():
            multi_ps.cleanup_distributed()
            self.log(f"PS rank {self.ps_rank}: Cleaned up distributed process group")

    def _receive_initial_model_from_ps0(self):
        """Non-zero PS ranks wait for PS0 to broadcast the initial model, then initialize locally and switch to INIT_SENDING."""
        try:
            self.log(f"PS rank {self.ps_rank}: Waiting to receive initial model from PS0 ...")
            stats = {}
            model = multi_ps.receive_initial_model_from_ps0(stats=stats)

            with self.ps.init_condition:
                self.ps._accept_initial_model(model, stats["bytes"])
                self.phase = Phase.INIT_SENDING
                self.log("Received initial model from PS0 via torch.distributed. Switching to INIT_SENDING phase.")
                self.ps.init_condition.notify_all()
        except Exception as e:
            # Log any exception to help diagnose startup issues
            self.log(f"PS rank {self.ps_rank}: Error receiving initial model from PS0: {e}")

    # ---- initial model (hooks called under the lock)
    def check_initial_upload(self):
        assert self.phase == Phase.INIT_RECEIVING, "Parameter Server is not in INIT_RECEIVING phase"
        # Enforce single-PS origin: only PS rank 0 accepts initial model uploads from clients
        if self.enable_ps_allreduce:
            assert self.ps_rank == 0, "Only PS rank 0 accepts initial model. This PS will receive it via torch.distributed broadcast."

    def install_initial_model(self, model):
        """Returns the state of version 0."""
        self.model = model
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)   # We are simply applying the gradients directly to the model
        return copy.deepcopy(self.model.state_dict())

    def initial_model_installed(self, buffer, nbytes):
        self.log("Received initial model and initialized optimizer on Parameter Server")

        # If multi-PS, broadcast the serialized initial model to other PS ranks using torch.distributed
        if self.enable_ps_allreduce and self.ps_rank == 0 and self.num_ps > 1:
            try:
                serialized_model_bytes = buffer.getvalue()
                self.log(f"PS rank 0: Broadcasting initial model ({len(serialized_model_bytes)/(1024*1024):.2f} MB) to other PS ranks ...")
                dist.broadcast_object_list([serialized_model_bytes], src=0)
                self.log("PS rank 0: Broadcast of initial model to other PS ranks completed.")
            except Exception as e:
                self.log(f"PS rank 0: Failed to broadcast initial model to other PS ranks: {e}")

        if self.ps.num_workers == 1:
            self.phase = Phase.RECEIVING
            self.log("Single worker detected. Skipping INIT_SENDING phase and switching directly to RECEIVING phase.")
            self.last_sync_time = time.time()
            self.ps.round_condition.notify_all()
        else:
            self.phase = Phase.INIT_SENDING
            self.log("Switching to INIT_SENDING phase.")

    def initial_model_ready(self):
        return self.phase == Phase.INIT_SENDING

    def initial_model_acknowledged(self):
        self.init_send_counter -= 1
        self.log(f"Notified that initial model (version {self.ps.model_version}) was received by a worker. Remaining workers: {self.init_send_counter}")

        if self.init_send_counter == 0:
            self.phase = Phase.RECEIVING
            self.log("All initial models sent and received. Switching to RECEIVING phase.")
            assert self.last_sync_time is None, "Last sync time should be None"
            self.last_sync_time = time.time()
            self.ps.init_condition.notify_all()
            self.ps.round_condition.notify_all()

    # ---- rounds (hooks called under the lock, except the decoders)
    def should_sync(self):
        while self.phase != Phase.RECEIVING:
            self.ps.round_condition.wait()  # Wait for the RECEIVING phase to start
        return (time.time() - self.last_sync_time) >= self.ps.sync_interval

    def decode_gradients(self, buffer, nbytes):
        raw = None
        if self.codec.enabled:
            grads, big_steps, version, stats = self.codec.decode_gradients(buffer)
            self.log(stats.decode_line("gradients"))
            if self.ps.telemetry is not None:
                # uncompressed size of a compressed update: its tensors at the wire dtype (numel * element
                # size, the client's CompressionStats.ratio denominator too)
                raw = raw_tensor_bytes(grads, self.dtype)
        else:
            data = torch.load(buffer, weights_only=False)
            grads = data['grads']
            big_steps = data['big_steps']
            version = data['model_version']
        return Upload(GRADIENTS, version, nbytes, grads, big_steps, raw)

    def wait_for_uploads(self):
        while self.phase != Phase.RECEIVING:
            self.ps.round_condition.wait()

    def pending(self, kind):
        """Uploads (fresh and stale) of the round being received."""
        return self.curr_update_size if self.phase == Phase.RECEIVING else 0

    def fresh(self, kind):
        return self.total_aggregated_worker_num

    def add_upload(self, upload, stale):
        if not stale:
            grads = upload.content
            if self.accumulated_grads is None:
                self.accumulated_grads = [g.float().clone() for g in grads]  # Convert to float32
            else:
                for acc_grad, grad in zip(self.accumulated_grads, grads):
                    acc_grad += grad.float()  # Convert to float32 before adding
            self.total_aggregated_worker_num += 1

        self.total_big_steps += upload.big_steps
        self.curr_update_size += 1
        self.log(f"Received gradients (version {upload.version}) from worker. Current update size: {self.curr_update_size}/{self.ps.num_workers}. Big steps: {upload.big_steps}")
        return True   # a stale upload is part of the round: its sender waits for the round's parameters

    def aggregate(self, kind):
        """Mean of the fresh uploads, SGD step, optional all-reduce; switches to SENDING. Returns
        (aggregated workers, all-reduce seconds) for the telemetry."""
        self.round_participants = self.curr_update_size
        if self.total_aggregated_worker_num == 0:
            # only stale uploads: nothing to apply; their senders get the current parameters
            self.log(f"Round {self.client_ps_round_counter + 1}: no update of the current version among "
                     f"{self.curr_update_size} upload(s); serving the current parameters (version "
                     f"{self.ps.model_version}) without a model update. Switching to SENDING phase.")
            self.phase = Phase.SENDING
            return 0, 0.0

        # Assert that the number of accumulated gradients matches the number of model parameters
        assert len(list(self.model.parameters())) == len(self.accumulated_grads), \
            "Mismatch between number of model parameters and accumulated gradients"

        # Average the gradients based on the number of workers that have sent gradients
        self.log(f"Averaging gradients based on {self.total_aggregated_worker_num} workers")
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
        self.log(f"All gradients received and applied. Total big steps: {self.total_big_steps}. Switching to SENDING phase.")

        # Increment round counter after local model update
        self.client_ps_round_counter += 1

        allreduce_s = 0.0
        # Check if it's time for PS-to-PS sync
        if (self.enable_ps_allreduce and
                self.client_ps_round_counter % self.ps_sync_interval == 0):
            # Phase transition: RECEIVING → ALLREDUCE_SYNC → SENDING
            self.phase = Phase.ALLREDUCE_SYNC
            self.log(f"Round {self.client_ps_round_counter}: triggering PS all-reduce sync.")
            all_reduce_start_time = time.time()
            self.perform_model_allreduce()
            all_reduce_end_time = time.time()
            self.phase = Phase.SENDING
            allreduce_s = all_reduce_end_time - all_reduce_start_time
            self.log(f"PS all-reduce sync complete. Time taken: {allreduce_s:.2f} seconds. Switching to SENDING phase.")
        else:
            # Normal path: RECEIVING → SENDING
            self.phase = Phase.SENDING
            self.log(f"Round {self.client_ps_round_counter}: local update only. Switching to SENDING phase.")

        self.ps._publish_version(copy.deepcopy(self.model.state_dict()))
        return self.total_aggregated_worker_num, allreduce_s

    def wait_for_result(self, kind):
        while self.phase != Phase.SENDING:
            self.ps.round_condition.wait()

    def encode_result(self, kind):
        if self.codec.enabled:
            buffer, stats = self.codec.encode_state(self.model.state_dict(), self.ps.model_version, self.dtype)
            self.log(stats.encode_line("parameters"))
            return buffer.getvalue()
        return self.ps._serialize({
            'model_state': {k: v.to(self.dtype) for k, v in self.model.state_dict().items()},
            'version': self.ps.model_version
        })

    def parameters_acknowledged(self):
        self.curr_update_size -= 1
        self.log(f"Notified that parameters (version {self.ps.model_version}) were received. Remaining updates: {self.curr_update_size}")

        if self.curr_update_size == 0:
            self.accumulated_grads = None
            self.total_big_steps = 0
            self.total_aggregated_worker_num = 0
            self.phase = Phase.RECEIVING
            self.log(f"All parameters sent and received. Switching back to RECEIVING phase. Time since last sync: {time.time() - self.last_sync_time:.2f}s")
            self.last_sync_time = time.time()
            self.ps.round_condition.notify_all()

    def expected_acks(self):
        return self.round_participants


class FinetuneRounds:
    """``--task_type finetune``: named pseudo-gradients (lora, hybrid_lora) averaged per parameter and subtracted
    from the global state; RAVAN states (ravan) averaged per ``lora_R_`` parameter. No phases: the model version
    counts the aggregations; ``--sync_mode sync`` makes an update request wait for its round, ``async`` answers
    at once and the clients poll ``CheckSyncStatus``."""

    detailed_log = False       # one line per upload and per aggregation (the harness goldens rely on it)
    serves_ravan = True
    ps_rank = 0                # multi-PS is pretraining-only (the CLI refuses its flags for finetuning)
    chunk_size = 1024 * 1024
    stats_interval = 60        # a "Server stats" line every minute

    def __init__(self, ps, use_low_precision=False, sync_mode='async', adaptation=None, sync_wait_timeout=600.0):
        self.ps = ps
        self.log = ps.log_and_print
        # 'async': clients poll CheckSyncStatus (time-based). 'sync': clients sync every N big steps (client
        # --sync_mode sync); the PS answers SendUpdatedParameters / SendRavanUpdate only after the round that
        # the asking client contributed to has been aggregated, and discards stale uploads.
        self.sync_mode = sync_mode
        self.discards_stale = (sync_mode == 'sync')
        self.adaptation = adaptation
        self.sync_wait_timeout = sync_wait_timeout
        self.initial_model_wait = sync_wait_timeout   # SendInitialModel waits for worker 0's upload (the client tries once)
        self.log(f"Finetuning PS: sync_mode={sync_mode}" + (f", adaptation={adaptation}" if adaptation else ""))
        if use_low_precision:
            ps.logger.warning("--use_low_precision has no effect on the finetuning PS (states are sent as received)")

        # The uploads of the pending round, per kind: {parameter name: pseudo-gradient} (GRADIENTS) or
        # {parameter name: s_i * R_i} (RAVAN), one dict per worker. The global model state is ps.latest_model_state.
        self.uploads = {GRADIENTS: [], RAVAN: []}
        self.global_ravan_state = None

        self.should_sync_flag = False
        self.last_sync_time = time.time()
        threading.Thread(target=self._sync_timer, daemon=True).start()

    @staticmethod
    def rpc_threads(num_workers):
        # The sync-mode waits block in handler threads: keep more threads than clients
        return 10

    def statistics(self):
        return {'accumulated_gradients': len(self.uploads[GRADIENTS]),
                'accumulated_ravan_states': len(self.uploads[RAVAN]),
                'has_global_ravan_state': self.global_ravan_state is not None}

    def cleanup(self):
        pass

    def _round_full(self):
        return any(len(uploads) >= self.ps.num_workers for uploads in self.uploads.values())

    def _sync_timer(self):
        while True:
            time.sleep(self.ps.sync_interval)
            with self.ps.lock:
                if self._round_full():
                    self.should_sync_flag = True
                    self.log("Sync timer triggered - setting should_sync=True")

    # ---- initial model (hooks called under the lock)
    def check_initial_upload(self):
        pass

    def install_initial_model(self, model):
        """Returns the global state of version 0: a copy of the uploaded model's state."""
        state = model.state_dict() if hasattr(model, 'state_dict') else model   # a module or a state dict
        return {k: v.clone() for k, v in state.items()}

    def initial_model_installed(self, buffer, nbytes):
        self.log(f"Received initial model ({nbytes / MB:.2f}MB) with {len(self.ps.latest_model_state)} parameters")

    def initial_model_ready(self):
        return self.ps.initial_model is not None

    def initial_model_acknowledged(self):
        pass

    # ---- rounds (hooks called under the lock, except the decoders)
    def should_sync(self):
        current_time = time.time()
        # Trigger sync based on time or accumulation
        should_sync = (self.should_sync_flag or
                       current_time - self.last_sync_time >= self.ps.sync_interval or
                       self._round_full())
        if should_sync:
            self.should_sync_flag = False
            self.last_sync_time = current_time
            self.log("Sync status check: triggering sync")
        return should_sync

    def decode_gradients(self, buffer, nbytes):
        data = torch.load(buffer, map_location='cpu', weights_only=False)
        if 'names' not in data:
            raise ValueError(
                "gradient payload without 'names': this PS needs the client to send "
                "the parameter name of every pseudo-gradient"
            )
        return Upload(GRADIENTS, data['model_version'], nbytes, dict(zip(data['names'], data['grads'])))

    def decode_ravan_state(self, buffer, nbytes):
        data = torch.load(buffer, map_location='cpu', weights_only=False)
        return Upload(RAVAN, data['version'], nbytes, data['ravan_state'])

    def wait_for_uploads(self):
        pass

    def pending(self, kind):
        return len(self.uploads[kind])

    fresh = pending   # stale uploads never join a finetuning round

    def add_upload(self, upload, stale):
        if stale:
            return False   # its sender fetches the current state
        uploads = self.uploads[upload.kind]
        uploads.append(upload.content)
        size_mb = upload.nbytes / MB
        if upload.kind == GRADIENTS:
            self.log(f"Received gradients ({size_mb:.2f}MB) - "
                     f"Total accumulated: {len(uploads)}/{self.ps.num_workers}")
        else:
            self.log(f"Received RAVAN state ({size_mb:.2f}MB) with {len(upload.content)} parameters - "
                     f"Total accumulated: {len(uploads)}/{self.ps.num_workers}")
            self.ps.logger.debug(f"Received RAVAN parameters: {list(upload.content.keys())[:5]}...")
        return True

    def aggregate(self, kind):
        """Returns (aggregated workers, 0.0) for the telemetry."""
        uploads = self.uploads[kind]
        workers = len(uploads)
        if kind == GRADIENTS:
            self._apply_pseudo_gradients(uploads)
        else:
            self._aggregate_ravan_states(uploads)
        uploads.clear()
        self.ps._publish_version(self.ps.latest_model_state)
        label = "LoRA gradient" if kind == GRADIENTS else "RAVAN"
        self.log(f"{label} aggregation complete - new version: {self.ps.model_version}")
        return workers, 0.0

    def _apply_pseudo_gradients(self, uploads):
        self.log("Aggregating LoRA gradients...")

        # Average the pseudo-gradients (global - local) of every parameter over the
        # workers that sent it and apply them with SGD, lr 1.0, as the pretraining PS
        # does: the new global value is the mean of the workers' local values.
        global_state = self.ps.latest_model_state
        names = []
        for grads in uploads:
            names.extend(n for n in grads if n not in names)

        applied = 0
        missing = []
        for name in names:
            grad_list = [grads[name].float() for grads in uploads if grads.get(name) is not None]
            if not grad_list:
                continue
            avg_grad = torch.stack(grad_list).mean(dim=0)
            if global_state is not None and name in global_state:
                target = global_state[name]
                target -= avg_grad.to(target.dtype)
                applied += 1
            else:
                missing.append(name)
        self.log(f"Applied averaged pseudo-gradients to {applied} parameters from {len(uploads)} workers")
        if missing:
            self.ps.logger.warning(f"{len(missing)} parameters not in the global state, ignored: {missing[:5]}")

    def _aggregate_ravan_states(self, uploads):
        self.log(f"Aggregating RAVAN states from {len(uploads)} clients...")
        for i, state in enumerate(uploads):
            self.ps.logger.debug(f"Client {i} RAVAN parameters: {len(state)} params")

        self.global_ravan_state = aggregate_ravan_states(uploads)
        if self.global_ravan_state:
            self.log(f"RAVAN aggregation complete - Aggregated {len(self.global_ravan_state)} parameters")
            self.ps.logger.debug(f"Aggregated parameters: {list(self.global_ravan_state.keys())[:5]}...")
        else:
            self.ps.logger.warning("RAVAN aggregation resulted in empty state")

    def wait_for_result(self, kind):
        if self.sync_mode != 'sync':
            return
        if kind == GRADIENTS:
            done, what = (lambda: not self.uploads[GRADIENTS]), "parameters"
        else:
            done, what = (lambda: not self.uploads[RAVAN] and self.global_ravan_state is not None), "RAVAN update"
        if not self.ps.round_condition.wait_for(done, timeout=self.sync_wait_timeout):
            self.ps.logger.warning(
                f"Sync mode: waited {self.sync_wait_timeout:.0f}s for the round to complete; "
                f"sending the current {what} (version {self.ps.model_version})"
            )

    def encode_result(self, kind):
        """The serialized result of the last round of ``kind`` (None: nothing to send yet)."""
        if kind == GRADIENTS:
            if self.ps.latest_model_state is None:
                return None
            # the whole global state; the client loads the parameters it trains
            return self.ps._serialize({'model_state': self.ps.latest_model_state, 'version': self.ps.model_version})
        if self.global_ravan_state is None:
            return None
        self.log(f"Sending RAVAN update with {len(self.global_ravan_state)} parameters, "
                 f"version: {self.ps.model_version}")
        return self.ps._serialize({'ravan_state': self.global_ravan_state, 'version': self.ps.model_version})

    def parameters_acknowledged(self):
        pass

    def expected_acks(self):
        return self.ps.num_workers


# Multi-PS all-reduce is pretraining-only infrastructure: these flags are accepted only with
# --task_type pretrain (finetuning tasks decide their own aggregation strategy).
# --task_type finetune serves named pseudo-gradients (lora / hybrid_lora) and RAVAN states (ravan)
# through FinetuneRounds; --sync_mode and --adaptation belong to it.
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

def serve(rpc_master_port, rpc_num_workers, sync_interval, log_folder, use_low_precision=False, task_type='pretrain',
          telemetry=None, round_timeout=0.0, **task_options):
    """Run the PS of ``task_type`` until it is stopped. ``task_options``: the keyword arguments of
    ``PretrainRounds`` (multi-PS, payload compression) or ``FinetuneRounds`` (sync_mode, adaptation)."""
    parameter_server = ParameterServer(rpc_num_workers, sync_interval, log_folder, use_low_precision, task_type,
                                       telemetry=telemetry, round_timeout=round_timeout, **task_options)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=parameter_server.rounds.rpc_threads(rpc_num_workers)))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(parameter_server, server)
    server.add_insecure_port(f'[::]:{rpc_master_port}')
    parameter_server.log_and_print(f"Parameter server starting on [::]:{rpc_master_port}")

    stats_interval = parameter_server.rounds.stats_interval
    try:
        server.start()
        if stats_interval is None:
            server.wait_for_termination()
        else:
            while server.wait_for_termination(timeout=stats_interval):   # True: timed out, still serving
                parameter_server.log_and_print(f"Server stats: {parameter_server.statistics()}")
    except KeyboardInterrupt:
        parameter_server.log_and_print("Shutting down parameter server...")
        server.stop(0)
    finally:
        parameter_server.rounds.cleanup()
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
        task_options = dict(sync_mode=args.sync_mode, adaptation=args.adaptation)
    else:
        task_options = dict(ps_rank=args.ps_rank, num_ps=args.num_ps, ps_sync_interval=args.ps_sync_interval,
                            master_addr=args.dist_master_addr, master_port=args.dist_master_port,
                            payload_compression=args.payload_compression, quantization_mode=args.quantization_mode)
    serve(args.rpc_master_port, args.rpc_num_workers, args.sync_interval, args.log_folder, args.use_low_precision,
          task_type=args.task_type, telemetry=telemetry, round_timeout=args.round_timeout, **task_options)

if __name__ == "__main__":
    main()
