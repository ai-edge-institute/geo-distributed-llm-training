"""Parameter server of both task types: ``python -m server.parameter_server --task_type pretrain | finetune``.

One gRPC servicer, ``ParameterServer``, implements every RPC of the ``ParameterServer`` service once: the
logger and log format, data-size accounting, the PS telemetry hooks (``client.utils.telemetry.PSRoundStats``),
the model version, the join and the client sessions (protocol version 2), the initial-model handshake
(``NegotiateInitialUpload``, ``ReceiveInitialModel``, ``SendInitialModel``, ``Notify*``), ``GetLatestModelState``,
chunked streaming, the round timer (``--round_timeout``) and the stale-update discard, the acknowledgement
timeout (``--ack_timeout``) and the "waiting for" lines, the CLI and ``serve()``.

The steps that differ between the task types are the hooks of a round strategy, one class per task type in
this file, held by the servicer as ``self.rounds``:

==================  ==========================================  =============================================
step                ``PretrainRounds`` (``pretrain``)            ``FinetuneRounds`` (``finetune``)
==================  ==========================================  =============================================
uploads             dense pseudo-gradients, torch.save or        named pseudo-gradients (lora, hybrid_lora) and
                    ``PayloadCodec`` (payload compression)       RAVAN states (ravan), torch.save
aggregation         mean over the fresh uploads, SGD lr 1.0 on   mean per named parameter subtracted from the
                    the parameters (by name, in the bootstrap    global state (lora, hybrid_lora); mean of the
                    client's parameters() order); every          RAVAN products ``s_i * R_i`` (ravan)
                    ``--ps_sync_interval`` rounds a multi-PS
                    all-reduce (``server/multi_ps.py``)
round control       phase machine (INIT_RECEIVING, INIT_SENDING, version counter; ``--sync_mode sync``: an
                    RECEIVING, SENDING, ALLREDUCE_SYNC) driven   update request waits for the round's
                    by the ``Notify*`` acknowledgements;         aggregation (at most ``--round_wait``);
                    ``CheckSyncStatus`` after ``--sync_seconds`` ``async``: answered at once, the clients poll
                                                                 ``CheckSyncStatus``
download            the whole model                              the parameters the round's uploads named
stale upload        not in the mean, still counted in the        ``sync`` mode: dropped; its sender gets the
                    round; its sender gets the round's result    current state (``async``: aggregated)
log                 every transfer with size and time            one line per upload and per aggregation, a
                    (``detailed_log``)                           statistics line every minute
==================  ==========================================  =============================================

Sessions (protocol version 2): a client joins once (``NegotiateInitialUpload``) and gets a session token; every
later request carries its rank and the token. A round expects one upload per rank that has not been dropped; a
client that does not acknowledge a result within ``--ack_timeout`` is dropped (logged by rank) and the round goes
on without it; it comes back with ``--restore_from_failure`` (or ``--ps_reconnect``). Refusals are answered with
``INVALID_ARGUMENT`` / ``FAILED_PRECONDITION``, a message naming the rank, and the trailing metadata
``gdlt-refusal: <reason>``.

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
import secrets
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
from shared.compression.compression import cast_state, raw_tensor_bytes
from shared.model_payload import check_initial_payload, load_payload, retie

from server import multi_ps

MB = 1024 * 1024

PROTOCOL_VERSION = 2       # NegotiationRequest / NegotiationResponse.protocol_version
WAIT_LOG_INTERVAL = 60.0   # a "waiting for" line after this long without progress, then at this interval
MONITOR_TICK = 1.0         # the monitor thread (acknowledgement timeout, waiting lines) wakes this often
HANDLER_WAIT_TICK = 5.0    # a waiting handler checks this often whether its client is still there

JOIN_NAMES = {parameter_server_pb2.JOIN_INITIAL: "initial", parameter_server_pb2.JOIN_RESTORE: "restore",
              parameter_server_pb2.JOIN_RECONNECT: "reconnect"}
ACTION_NAMES = {parameter_server_pb2.UPLOAD_INITIAL: "uploads the initial model",
                parameter_server_pb2.DOWNLOAD_INITIAL: "downloads the initial model",
                parameter_server_pb2.DOWNLOAD_LATEST: "downloads the latest model"}
REFUSAL_KEY = "gdlt-refusal"   # trailing metadata of a refusal: its reason (the client reads it)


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


class Refused(Exception):
    """A request the PS refuses: answered with ``code`` and ``details``; ``reason`` (a short word) goes to the
    trailing metadata ``gdlt-refusal``, from which the client tells a restarted PS from other refusals."""

    def __init__(self, code, reason, details):
        super().__init__(details)
        self.code = code
        self.reason = reason
        self.details = details


class Gone(Exception):
    """The client of a waiting handler went away (cancelled, deadline, disconnected): the handler returns."""


@dataclass
class Session:
    """One join of a client: its rank, the token handed out, the peer address and the join kind."""
    rank: int
    token: str
    peer: str
    join: str                  # initial | restore | reconnect
    action: int                # the JoinAction handed out
    since: float
    state: str = "live"        # live | dead (dropped: no acknowledgement in time) | replaced (the rank joined again)
    why: str = ""              # why it is not live


@dataclass
class Upload:
    """One client upload, decoded by the round strategy."""
    kind: str                         # GRADIENTS or RAVAN
    version: int                      # the model version the sender's update is based on
    nbytes: int                       # payload size on the wire
    content: object                   # pretraining: list of tensors; finetuning: {parameter name: tensor}
    big_steps: int = 0
    raw_bytes: Optional[int] = None   # uncompressed size of a compressed payload (telemetry comp_ratio)
    rank: int = -1                    # the sender (set by the servicer)
    session: str = ""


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


def _rpc(what, response=parameter_server_pb2.EmptyResponse):
    """Handler wrapper: a ``Refused`` is answered with its code and details (logged as a warning), a ``Gone`` ends
    the handler quietly, any other exception is logged as "Error <what>: ..." and answered with INTERNAL. A unary
    handler that fails returns an empty ``response`` (the type the RPC declares)."""
    def wrap(method):
        if inspect.isgeneratorfunction(method):
            @functools.wraps(method)
            def streaming(self, request, context):
                try:
                    yield from method(self, request, context)
                except Refused as e:
                    self._refuse(context, what, e)
                except Gone:
                    return
                except Exception as e:
                    self._rpc_failed(context, what, e)
            return streaming

        @functools.wraps(method)
        def unary(self, request, context):
            try:
                return method(self, request, context)
            except Refused as e:
                self._refuse(context, what, e)
            except Gone:
                pass
            except Exception as e:
                self._rpc_failed(context, what, e)
            return response()
        return unary
    return wrap


def _ranks(ranks):
    return "[" + ", ".join(str(r) for r in sorted(ranks)) + "]"


class ParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    """The servicer of both task types; ``self.rounds`` (``PretrainRounds`` or ``FinetuneRounds``) holds the
    task-specific round state and steps. Every RPC handler is written here, once."""

    def __init__(self, num_workers, sync_interval, log_folder, use_low_precision=False, task_type='pretrain',
                 telemetry=None, round_timeout=0.0, ack_timeout=600.0, **task_options):
        self.task_type = task_type
        self.num_workers = num_workers
        self.sync_interval = sync_interval
        self.use_low_precision = use_low_precision
        self.telemetry = telemetry    # client.utils.telemetry.PSRoundStats (--enable_stats_upload) or None

        self.lock = threading.Lock()
        self.init_condition = threading.Condition(self.lock)    # initial-model handshake
        self.round_condition = threading.Condition(self.lock)   # rounds

        # Model version: 0 once the initial model is in (or the version a reconnecting worker 0 uploaded), +1 per
        # aggregated round
        self.model_version = -1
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

        # Sessions (protocol version 2): the current session of every rank that joined, the ranks dropped for a
        # missing acknowledgement (--ack_timeout; a dropped rank is not expected in a round until it joins again)
        self.ps_id = secrets.token_hex(4)
        self.sessions: Dict[int, Session] = {}
        self.dead_ranks = set()
        self.ack_timeout = float(ack_timeout or 0.0)

        # "waiting for" lines (monitor thread) and the stop of the process (serve(); fatal())
        self._wait_status = None
        self._wait_since = self._last_wait_log = time.time()
        self.stopping = threading.Event()
        self.fatal_error = None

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
            if self.dead_ranks:
                stats['dropped_workers'] = sorted(self.dead_ranks)
            return stats

    # ---- errors and refusals
    def _rpc_failed(self, context, what, error):
        self.logger.error(f"Error {what}: {error}")
        context.set_code(grpc.StatusCode.INTERNAL)
        context.set_details(str(error))

    def _refuse(self, context, what, refusal):
        self.logger.warning(f"Refused {what}: {refusal.details}")
        context.set_trailing_metadata(((REFUSAL_KEY, refusal.reason),))
        context.set_code(refusal.code)
        context.set_details(refusal.details)

    @staticmethod
    def _unavailable(context, details):
        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details(details)

    def _unimplemented(self, context, rpc):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details(f"{rpc}: not served with --task_type {self.task_type}")

    def fatal(self, message):
        """Stop the PS process with an error (multi-PS failures): logged, then serve() stops the server."""
        self.logger.error(f"{message}; stopping the parameter server")
        self.fatal_error = message
        self.stopping.set()

    # ---- sessions (protocol version 2)
    def _check_rank(self, rank, rpc):
        if not 0 <= rank < self.num_workers:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "rank",
                          f"{rpc}: worker rank {rank} is outside [0, {self.num_workers}) of this parameter server "
                          f"(--rpc_num_workers {self.num_workers}): check --rpc_worker_rank and --rpc_num_workers of "
                          f"the clients and of the parameter server")

    def _identify(self, rank, token, rpc, peer=None):
        """Under the lock: the live session (rank, token) of a request, else ``Refused``."""
        if not token:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "protocol",
                          f"{rpc}: request without a session from {peer or 'a client'} (worker rank {rank}): the "
                          f"client speaks protocol version 1 or did not join; this parameter server speaks protocol "
                          f"version {PROTOCOL_VERSION}: run the clients and the parameter server from the same version "
                          f"of the code")
        if not token.startswith(self.ps_id + "-"):
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "restarted",
                          f"{rpc}: worker {rank}: session {token} was handed out by an earlier parameter server process; "
                          f"this parameter server ({self.ps_id}) was restarted and has "
                          + (f"model version {self.model_version}" if self.latest_model_state is not None else "no model")
                          + ": relaunch the client with --restore_from_failure, or run the clients with --ps_reconnect")
        self._check_rank(rank, rpc)
        current = self.sessions.get(rank)
        if current is None or current.token != token:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "replaced",
                          f"{rpc}: worker {rank}: session {token} is no longer valid: the rank joined again "
                          f"(session {current.token if current else '-'} from {current.peer if current else '-'}); "
                          f"two clients run with --rpc_worker_rank {rank}, or a restarted client replaced this one")
        if current.state != "live":
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "dropped",
                          f"{rpc}: worker {rank}: session {token} was dropped ({current.why}); relaunch the client "
                          f"with --restore_from_failure")
        return current

    def _client(self, request, context, rpc):
        """The live session of a ``ClientRequest`` (takes the lock)."""
        with self.lock:
            return self._identify(request.worker_rank, request.session, rpc, context.peer())

    def _check_compat(self, request):
        """The join's task type, adaptation and payload compression against this PS (``Refused`` on a mismatch)."""
        mine = self.rounds.compat()
        problems = []
        if request.task_type != mine['task_type']:
            problems.append(f"task type: client {request.task_type or '?'}, parameter server {mine['task_type']} "
                            f"(--task_type)")
        elif mine.get('adaptation') and request.adaptation != mine['adaptation']:
            problems.append(f"adaptation: client {request.adaptation or '?'}, parameter server "
                            f"{mine['adaptation']} (--adaptation)")
        if request.payload_compression != mine['payload_compression']:
            problems.append(f"payload compression: client {request.payload_compression or '?'}, parameter server "
                            f"{mine['payload_compression']} (--payload_compression)")
        elif mine['payload_compression'] != 'off' and request.quantization_mode != mine['quantization_mode']:
            problems.append(f"quantization mode: client {request.quantization_mode or '?'}, parameter server "
                            f"{mine['quantization_mode']} (--quantization_mode)")
        if problems:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "mismatch",
                          f"join of worker {request.worker_rank}: " + "; ".join(problems)
                          + ": start the clients and the parameter server with the same settings")

    def _join_action(self, rank, kind):
        """Under the lock: what a join of ``kind`` does next (a JoinAction), or ``Refused``."""
        has_model = self.latest_model_state is not None
        bootstrap = self.rounds.ps_rank == 0 and rank == 0
        if kind == "initial":
            if bootstrap:
                if has_model or not self.rounds.in_initial_exchange():
                    raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "has-model",
                                  f"join of worker 0: this parameter server already has a model (version "
                                  f"{self.model_version}): relaunch worker 0 with --restore_from_failure, or start a "
                                  f"new parameter server for a new run")
                return parameter_server_pb2.UPLOAD_INITIAL
            if not self.rounds.serves_initial_download():
                raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "phase",
                              f"join of worker {rank}: this parameter server is past the initial model exchange "
                              f"(model version {self.model_version}): relaunch the client with --restore_from_failure")
            return parameter_server_pb2.DOWNLOAD_INITIAL
        if kind == "restore":
            if not has_model:
                raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "no-model",
                              f"join of worker {rank} with --restore_from_failure: this parameter server has no model "
                              f"(it was restarted, or worker 0 has not uploaded the initial model yet): start the "
                              f"clients without --restore_from_failure (worker 0 uploads the initial model), or run "
                              f"them with --ps_reconnect")
            return parameter_server_pb2.DOWNLOAD_LATEST
        # reconnect (--ps_reconnect): adopt the model of the PS, or take part in its initial model exchange
        if self.rounds.in_initial_exchange():
            if bootstrap and not has_model:
                return parameter_server_pb2.UPLOAD_INITIAL
            return parameter_server_pb2.DOWNLOAD_INITIAL
        return parameter_server_pb2.DOWNLOAD_LATEST

    def _end_session(self, session, state, why):
        """Under the lock: ``session`` is no longer live; the round no longer waits for it."""
        session.state = state
        session.why = why
        self.rounds.release(session.rank)
        self._progress()

    def _progress(self):
        """Under the lock: something moved (a join, an upload, an acknowledgement, a phase change)."""
        self._wait_since = time.time()

    def expected_workers(self):
        """Uploads a round waits for: one per rank that has not been dropped."""
        return self.num_workers - len(self.dead_ranks)

    def live_ranks(self):
        return sorted(r for r, s in self.sessions.items() if s.state == "live")

    def _wait(self, condition, predicate, context=None, session=None, timeout=None):
        """Under the lock: wait on ``condition`` until ``predicate()`` (True) or ``timeout`` seconds (False).
        Raises ``Gone`` when the client went away and ``Refused`` when its session ended while it waited."""
        deadline = None if timeout is None else time.time() + timeout
        while True:
            if session is not None and session.state != "live":
                raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "dropped" if session.state == "dead" else "replaced",
                              f"worker {session.rank}: session {session.token} ended ({session.why})")
            if predicate():
                return True
            if context is not None and not context.is_active():
                raise Gone()
            tick = HANDLER_WAIT_TICK
            if deadline is not None:
                tick = min(tick, deadline - time.time())
                if tick <= 0:
                    return False
            condition.wait(timeout=tick)

    # ---- payload transfer
    def _open_stream(self, request_iterator, rpc, context):
        """The first message of an upload stream and the session it names (identity on the first message)."""
        first = next(request_iterator, None)
        if first is None:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "empty", f"{rpc}: empty upload from {context.peer()}")
        with self.lock:
            session = self._identify(first.worker_rank, first.session, rpc, context.peer())
        return first, session

    def _read_stream(self, first, request_iterator, field, what, start_time):
        """Concatenate the chunks of a client stream (``first`` already read): (buffer at position 0, size)."""
        buffer = io.BytesIO()
        buffer.write(getattr(first, field))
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

    def _accept_initial_model(self, payload, nbytes):
        """Under the lock: the initial model (from worker 0, or from PS rank 0 on another PS rank) as a checked
        payload (``shared/model_payload.py``); its version becomes the model version (0, or the version a
        reconnecting worker 0 continues from)."""
        self._count_received(nbytes)
        self.model_version = payload['version'] - 1
        self._publish_version(self.rounds.install_initial_model(payload))
        self._progress()

    # ==================== Join and initial model ====================

    @_rpc("joining", parameter_server_pb2.NegotiationResponse)
    def NegotiateInitialUpload(self, request, context):
        rank, peer = request.worker_rank, context.peer()
        if request.protocol_version != PROTOCOL_VERSION:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "protocol",
                          f"join of worker {rank} from {peer}: the client speaks protocol version "
                          f"{request.protocol_version or 1}, this parameter server version {PROTOCOL_VERSION}: run "
                          f"the clients and the parameter server from the same version of the code")
        kind = JOIN_NAMES.get(request.join)
        if kind is None:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "join", f"join of worker {rank}: unknown join kind {request.join}")
        with self.lock:
            self._check_rank(rank, f"join ({kind})")
            self._check_compat(request)
            old = self.sessions.get(rank)
            if old is not None and old.state == "live" and kind == "initial":
                raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "duplicate",
                              f"join of worker {rank} from {peer}: worker {rank} already joined from {old.peer} "
                              f"(session {old.token}): two clients have --rpc_worker_rank {rank}, or a relaunched "
                              f"client lacks --restore_from_failure")
            action = self._join_action(rank, kind)
            token = f"{self.ps_id}-{rank}-{secrets.token_hex(4)}"
            note = ""
            if old is not None and old.state == "live":
                self._end_session(old, "replaced", f"worker {rank} joined again ({kind}) from {peer}")
                note = f"; replaces session {old.token} from {old.peer}"
            elif old is not None:
                note = f"; previous session {old.token} {old.state}"
            session = Session(rank, token, peer, kind, action, time.time())
            self.sessions[rank] = session
            if rank in self.dead_ranks:
                self.dead_ranks.discard(rank)
                note += "; the dropped worker is back"
            if action == parameter_server_pb2.DOWNLOAD_LATEST:
                self.rounds.release(rank)   # served by GetLatestModelState, not by a pending exchange
            self._progress()
            self.log_and_print(f"Worker {rank} joined ({kind}) from {peer}: session {token}, "
                               f"{ACTION_NAMES[action]}{note}")
            if request.num_workers and request.num_workers != self.num_workers:
                self.logger.warning(f"Worker {rank} runs with --rpc_num_workers {request.num_workers}; this parameter "
                                    f"server has {self.num_workers}")
            if request.use_low_precision != self.use_low_precision:
                self.logger.warning(f"Worker {rank} runs {'with' if request.use_low_precision else 'without'} "
                                    f"--use_low_precision, this parameter server "
                                    f"{'with' if self.use_low_precision else 'without'}")
            return parameter_server_pb2.NegotiationResponse(
                allowed=action == parameter_server_pb2.UPLOAD_INITIAL, session=token,
                protocol_version=PROTOCOL_VERSION, action=action, has_model=self.latest_model_state is not None,
                model_version=self.model_version, ps_id=self.ps_id)

    @_rpc("receiving initial model")
    def ReceiveInitialModel(self, request_iterator, context):
        start_time = time.time()
        first, session = self._open_stream(request_iterator, "ReceiveInitialModel", context)
        if session.action != parameter_server_pb2.UPLOAD_INITIAL:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "not-bootstrap",
                          f"ReceiveInitialModel: worker {session.rank} was not told to upload the initial model at its "
                          f"join (only worker 0 of PS rank 0 uploads it, while the parameter server has no model)")
        buffer, nbytes = self._read_stream(first, request_iterator, 'model_chunk', "initial model", start_time)
        try:
            payload = check_initial_payload(load_payload(buffer))
        except Exception as e:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "payload", f"initial model of worker {session.rank}: {e}")
        if payload['version'] != first.version:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "payload",
                          f"initial model of worker {session.rank}: version {payload['version']} in the payload, "
                          f"{first.version} in the request")
        with self.init_condition:
            self._identify(first.worker_rank, first.session, "ReceiveInitialModel")
            self.rounds.check_initial_upload()
            self._accept_initial_model(payload, nbytes)
            self.rounds.initial_model_installed(buffer, nbytes)
            self.init_condition.notify_all()
        return parameter_server_pb2.EmptyResponse()

    @_rpc("sending initial model")
    def SendInitialModel(self, request, context):
        with self.init_condition:
            session = self._identify(request.worker_rank, request.session, "SendInitialModel", context.peer())
            self._wait(self.init_condition, self.rounds.initial_model_ready, context, session,
                       timeout=self.rounds.initial_model_wait)
            if self.latest_model_state is None:
                self._unavailable(context, "No initial model available")
                return
            payload = self._serialize(self.rounds.initial_payload())
        yield from self._stream(payload, parameter_server_pb2.ModelResponse, 'model_chunk', "initial model",
                                "Sent initial model (version {version}) to a worker. Waiting for client notification.")

    @_rpc("acknowledging initial model")
    def NotifyInitialModelReceived(self, request, context):
        with self.init_condition:
            session = self._identify(request.worker_rank, request.session, "NotifyInitialModelReceived", context.peer())
            self.rounds.initial_model_acknowledged(session.rank)
            self._progress()
        return parameter_server_pb2.EmptyResponse()

    # ==================== Restarted workers ====================

    @_rpc("sending model state")
    def GetLatestModelState(self, request, context):
        with self.lock:
            self._identify(request.worker_rank, request.session, "GetLatestModelState", context.peer())
            if self.latest_model_state is None:
                self._unavailable(context, "No model state available")
                return
            payload = self._serialize({'model_state': self.latest_model_state, 'version': self.model_version})
        yield from self._stream(payload, parameter_server_pb2.ModelStateResponse, 'state_chunk', "latest model state",
                                "Sent latest model state (version {version}) to a restarted worker. "
                                "Waiting for client notification.")

    @_rpc("acknowledging model state")
    def NotifyModelStateReceived(self, request, context):
        with self.lock:
            session = self._identify(request.worker_rank, request.session, "NotifyModelStateReceived", context.peer())
            self._progress()
            self.log_and_print(f"Notified that latest model state (version {self.model_version}) was received by a "
                               f"restarted worker (worker {session.rank}).")
        return parameter_server_pb2.EmptyResponse()

    # ==================== Rounds ====================

    @_rpc("checking sync status", parameter_server_pb2.SyncStatusResponse)
    def CheckSyncStatus(self, request, context):
        with self.round_condition:
            session = self._identify(request.worker_rank, request.session, "CheckSyncStatus", context.peer())
            self._wait(self.round_condition, self.rounds.uploads_open, context, session)
            should_sync = self.rounds.should_sync()
        return parameter_server_pb2.SyncStatusResponse(should_sync=should_sync)

    @_rpc("receiving gradients")
    def ReceiveGradients(self, request_iterator, context):
        start_time = time.time()
        first, session = self._open_stream(request_iterator, "ReceiveGradients", context)
        buffer, nbytes = self._read_stream(first, request_iterator, 'gradient_chunk', "gradients", start_time)
        self._accept_upload(self.rounds.decode_gradients(buffer, nbytes), session, context)
        return parameter_server_pb2.EmptyResponse()

    @_rpc("receiving RAVAN state")
    def ReceiveRavanState(self, request_iterator, context):
        if not self.rounds.serves_ravan:
            self._unimplemented(context, "ReceiveRavanState")
            return parameter_server_pb2.EmptyResponse()
        start_time = time.time()
        first, session = self._open_stream(request_iterator, "ReceiveRavanState", context)
        buffer, nbytes = self._read_stream(first, request_iterator, 'payload', "RAVAN state", start_time)
        self._accept_upload(self.rounds.decode_ravan_state(buffer, nbytes), session, context)
        return parameter_server_pb2.EmptyResponse()

    @_rpc("sending parameters")
    def SendUpdatedParameters(self, request, context):
        yield from self._send_round_result(GRADIENTS, request, context, parameter_server_pb2.ParameterResponse,
                                           'parameter_chunk')

    @_rpc("sending RAVAN update")
    def SendRavanUpdate(self, request, context):
        if not self.rounds.serves_ravan:
            self._unimplemented(context, "SendRavanUpdate")
            return
        yield from self._send_round_result(RAVAN, request, context, parameter_server_pb2.RavanUpdateResponse, 'payload')

    @_rpc("acknowledging parameters")
    def NotifyParametersReceived(self, request, context):
        with self.round_condition:
            session = self._identify(request.worker_rank, request.session, "NotifyParametersReceived", context.peer())
            self.rounds.parameters_acknowledged(session)
            self._progress()
            if self.telemetry is not None:
                self.telemetry.notified(self.rounds.expected_acks())
        return parameter_server_pb2.EmptyResponse()

    def _accept_upload(self, upload, session, context):
        """One client upload into the round of its kind: accounting, telemetry, stale check, the strategy's
        accumulation, then the round's completion (every expected worker has sent) or the round timer (first
        upload)."""
        upload.rank, upload.session = session.rank, session.token
        with self.round_condition:
            self._wait(self.round_condition, self.rounds.uploads_open, context, session)
            self.rounds.check_upload(upload)
            self._count_received(upload.nbytes)
            if self.telemetry is not None:
                self.telemetry.received(upload.nbytes, upload.raw_bytes)
            first_of_round = self.rounds.pending(upload.kind) == 0
            stale = self._is_stale(upload)
            added = self.rounds.add_upload(upload, stale)
            self._progress()
            if not added:
                return
            if self.rounds.round_complete(upload.kind):
                self._complete_round(upload.kind, timed_out=False)
            elif first_of_round and self.round_timeout > 0:
                self._arm_round_timer(upload.kind)

    def _is_stale(self, upload):
        """Under the lock: True (logged, counted in telemetry) when the upload is based on an older model version
        than the current one and the strategy discards stale uploads; the strategy decides what it still does."""
        if not self.rounds.discards_stale or upload.version == self.model_version:
            return False
        if self.rounds.detailed_log:
            self.log_and_print(f"Received outdated {upload.kind} (version {upload.version}). "
                               f"Current version: {self.model_version}. Discarding.")
        relation = "<" if upload.version < self.model_version else ">"
        steps = f"; its {upload.big_steps} big steps are not applied" if self.rounds.counts_big_steps else ""
        self.log_and_print(f"Round {self.model_version + 1}: discarded stale update from worker {upload.rank} "
                           f"(version {upload.version} {relation} {self.model_version}); session {upload.session}{steps}")
        if self.telemetry is not None:
            self.telemetry.stale()
        return True

    def _send_round_result(self, kind, request, context, response, field):
        with self.round_condition:
            session = self._identify(request.worker_rank, request.session, f"Send{RESULT_NAME[kind].title()}",
                                     context.peer())
            wait = self.rounds.result_wait(kind)
            if not self._wait(self.round_condition, lambda: self.rounds.result_ready(kind), context, session,
                              timeout=wait):
                self.rounds.result_wait_expired(kind, session.rank, wait)
            payload = self.rounds.encode_result(kind)
            if payload is None:
                self._unavailable(context, f"No {RESULT_NAME[kind]} available")
                return
            if self.telemetry is not None:
                self.telemetry.sent(len(payload))
        yield from self._stream(payload, response, field, RESULT_NAME[kind],
                                "Sent updated parameters (version {version}). Waiting for client notification.")
        with self.lock:
            self.rounds.result_sent(session)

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
        self._progress()
        self.round_condition.notify_all()

    # ---- monitor thread: the acknowledgement timeout (--ack_timeout) and the "waiting for" lines
    def monitor(self):
        while not self.stopping.wait(MONITOR_TICK):
            try:
                with self.round_condition:
                    now = time.time()
                    if self.ack_timeout > 0:
                        for rank, (what, since) in sorted(self.rounds.awaited_acks().items()):
                            if now - since >= self.ack_timeout:
                                self._drop(rank, what)
                    self._log_wait(now)
            except Exception as e:   # never let the monitor die silently
                self.logger.error(f"monitor: {e}")

    def _drop(self, rank, what):
        """Under the lock: ``rank`` did not acknowledge ``what`` within --ack_timeout: its session is dropped, the
        phase (or round) goes on without it."""
        session = self.sessions.get(rank)
        token = session.token if session is not None else "none: never joined"
        label = self.rounds.round_label()
        self.dead_ranks.add(rank)
        self.logger.warning(f"{label}: worker {rank} (session {token}) did not acknowledge {what} within "
                            f"{self.ack_timeout:g} s; dropped")
        if self.telemetry is not None:
            self.telemetry.dropped()
        if session is not None and session.state == "live":
            self._end_session(session, "dead", f"no acknowledgement of {what} within {self.ack_timeout:g} s, {label}")
        else:
            self.rounds.release(rank)
            self._progress()
        for kind in (GRADIENTS, RAVAN):   # a round that only waited for the dropped worker is complete now
            if self.rounds.pending(kind) > 0 and self.rounds.round_complete(kind):
                self._complete_round(kind, timed_out=False)
        self.round_condition.notify_all()

    def _log_wait(self, now):
        """Under the lock: every WAIT_LOG_INTERVAL seconds without progress, what the PS waits for (F2)."""
        status = self.rounds.wait_status()
        if status != self._wait_status:
            self._wait_status = status
            self._last_wait_log = now
            return
        if status is None or now - self._wait_since < WAIT_LOG_INTERVAL or now - self._last_wait_log < WAIT_LOG_INTERVAL:
            return
        self._last_wait_log = now
        deadline = ""
        if self.ack_timeout > 0 and self.rounds.awaited_acks():
            deadline = f"; workers that do not acknowledge within {self.ack_timeout:g} s are dropped (--ack_timeout)"
        self.log_and_print(f"{status} (no progress for {now - self._wait_since:.0f} s; joined: "
                           f"{_ranks(self.live_ranks())}){deadline}")


class PretrainRounds:
    """``--task_type pretrain``: dense pseudo-gradients (``PayloadCodec``), mean + SGD lr 1.0 on the parameters, the
    phase machine driven by the ``Notify*`` acknowledgements, multi-PS all-reduce (``server/multi_ps.py``).

    The model is held as the bootstrap client's state dict (``self.state``, tied aliases sharing their tensor) and
    the parameters in its ``parameters()`` order (``self.params``, the order of the pseudo-gradients); no module is
    unpickled. A round's participants are the ranks that uploaded in it (``round_uploads``: rank -> session)."""

    detailed_log = True        # log every transfer (size, time, "Sent ..." lines)
    discards_stale = True      # a stale upload is left out of the mean (it still counts in the round)
    counts_big_steps = True    # uploads carry big steps (the round summary counts the applied ones)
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
                 quantization_mode='minmax_uint16',  # minmax_uint8 | minmax_uint16
                 ps_sync_timeout=1800.0):  # multi-PS: seconds to wait for the other parameter servers
        self.ps = ps
        self.log = ps.log_and_print
        self.phase = Phase.INIT_RECEIVING
        self.phase_since = time.time()
        self.state = None            # the model's state dict (by name)
        self.params = None           # the parameters in the bootstrap client's parameters() order
        self.param_names = None
        self.initial_meta = None     # model_args and tied of the initial payload (SendInitialModel)
        self.optimizer = None
        self.curr_update_size = 0
        self.accumulated_grads = None
        self.total_big_steps = 0
        self.total_aggregated_worker_num = 0
        self.round_uploads = {}      # rank -> session token: the participants of the round being received
        self.awaiting = {}           # rank -> session token: the participants whose acknowledgement SENDING awaits
        self.round_participants = ps.num_workers   # uploads of the round being sent (the acknowledgements to expect)
        self.last_sync_time = None

        # Distributed PS parameters
        self.ps_rank = ps_rank
        self.num_ps = num_ps
        self.ps_sync_interval = ps_sync_interval
        self.ps_sync_timeout = float(ps_sync_timeout)
        self.master_addr = master_addr
        self.master_port = master_port
        self.enable_ps_allreduce = (num_ps >= 2)  # Auto-enable if multiple PSs
        self.client_ps_round_counter = 0  # Count client-PS sync rounds
        if self.enable_ps_allreduce:
            self.log(f"Multi-PS setup: rank {ps_rank}/{num_ps}, sync interval: {ps_sync_interval}")

        # INIT_SENDING waits for the acknowledgement of every rank that downloads the initial model: all ranks but
        # the bootstrap worker 0 on PS rank 0, all ranks on the other parameter servers
        first = 1 if ps_rank == 0 else 0
        self.init_awaiting = set(range(first, ps.num_workers))

        self.dtype = torch.bfloat16 if use_low_precision else torch.float32
        self._result = None          # (model version, serialized round result): encoded once, served to every client

        # Payload compression of the per-round exchange (ReceiveGradients / SendUpdatedParameters)
        self.codec = PayloadCodec(payload_compression, quantization_mode)
        if self.codec.enabled:
            self.log(f"Payload compression: {self.codec.describe()}")

        if self.enable_ps_allreduce:
            self.setup_pytorch_distributed()
            if self.ps_rank != 0:
                # all workers download the initial model, which arrives from PS rank 0
                listener_thread = threading.Thread(target=self._receive_initial_model_from_ps0, daemon=True)
                listener_thread.start()

    @staticmethod
    def rpc_threads(num_workers):
        # Each client holds at most one waiting handler (an upload or a download waiting for its phase) plus a
        # control call; a client that died while waiting holds its handler until the wait notices: keep a margin
        return 2 * num_workers + 8

    def statistics(self):
        return {'phase': self.phase.name, 'round': self.client_ps_round_counter}

    def compat(self):
        return {'task_type': 'pretrain', 'adaptation': '', 'payload_compression': self.codec.mode,
                'quantization_mode': self.codec.quantization_mode}

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_since = time.time()

    def round_label(self):
        if self.phase in (Phase.INIT_RECEIVING, Phase.INIT_SENDING):
            return "Initial model"
        if self.phase == Phase.RECEIVING:
            return f"Round {self.client_ps_round_counter + 1}"
        return f"Round {self.client_ps_round_counter}"

    # ---- multi-PS all-reduce: thin delegates to server/multi_ps.py (pretraining only)
    def setup_pytorch_distributed(self):
        """Initialize PyTorch distributed process group for PS all-reduce"""
        multi_ps.setup_pytorch_distributed(self.ps_rank, self.num_ps, self.master_addr, self.master_port,
                                           timeout_s=self.ps_sync_timeout)
        self.log(f"PS rank {self.ps_rank} initialized distributed group (world_size={self.num_ps})")

    def perform_model_allreduce(self):
        """Perform all-reduce on model parameters using PyTorch distributed"""
        # Note: phase already set to ALLREDUCE_SYNC by caller
        multi_ps.perform_model_allreduce(
            self.params, self.num_ps, timeout_s=self.ps_sync_timeout,
            after_barrier=lambda: self.log(f"PS rank {self.ps_rank}: Starting model parameter all-reduce (round {self.client_ps_round_counter})"),
            after_allreduce=lambda: self.log(f"PS rank {self.ps_rank}: All-reduced model parameters"),
        )

    def cleanup(self):
        """Cleanup distributed process group"""
        if self.enable_ps_allreduce and dist.is_initialized():
            multi_ps.cleanup_distributed()
            self.log(f"PS rank {self.ps_rank}: Cleaned up distributed process group")

    def _receive_initial_model_from_ps0(self):
        """Non-zero PS ranks wait for PS0 to broadcast the initial model, then initialize locally and switch to
        INIT_SENDING. A failure stops this parameter server (it could never serve its clients)."""
        try:
            self.log(f"PS rank {self.ps_rank}: Waiting to receive initial model from PS0 ...")
            stats = {}
            serialized = multi_ps.receive_initial_model_from_ps0(stats=stats)
            payload = check_initial_payload(load_payload(serialized))
            with self.ps.init_condition:
                self.ps._accept_initial_model(payload, stats["bytes"])
                self._set_phase(Phase.INIT_SENDING)
                self.log("Received initial model from PS0 via torch.distributed. Switching to INIT_SENDING phase.")
                self.ps.init_condition.notify_all()
        except Exception as e:
            self.ps.fatal(f"PS rank {self.ps_rank}: failed to receive the initial model from PS rank 0: {e}")

    # ---- initial model (hooks called under the lock)
    def in_initial_exchange(self):
        return self.phase in (Phase.INIT_RECEIVING, Phase.INIT_SENDING)

    def serves_initial_download(self):
        return self.phase in (Phase.INIT_RECEIVING, Phase.INIT_SENDING)

    def check_initial_upload(self):
        if self.phase != Phase.INIT_RECEIVING:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "phase",
                          f"ReceiveInitialModel: this parameter server already has its initial model (phase "
                          f"{self.phase.name}, version {self.ps.model_version})")
        # Enforce single-PS origin: only PS rank 0 accepts initial model uploads from clients
        if self.enable_ps_allreduce and self.ps_rank != 0:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "phase",
                          "ReceiveInitialModel: only PS rank 0 accepts the initial model; this PS receives it from "
                          "PS rank 0")

    def install_initial_model(self, payload):
        """The parameters of the initial payload, by name; returns the state of its version."""
        self.state = retie(payload['state'], payload['tied'])
        self.param_names = list(payload['param_names'])
        self.initial_meta = {'model_args': payload['model_args'], 'tied': dict(payload['tied'])}
        # Parameters sharing the state's storage: SGD (lr 1.0) updates self.state in place
        self.params = [torch.nn.Parameter(self.state[name]) for name in self.param_names]
        self.optimizer = torch.optim.SGD(self.params, lr=1.0)   # We are simply applying the gradients directly to the model
        return copy.deepcopy(self.state)

    def initial_payload(self):
        """SendInitialModel: the model in the initial-payload format, at the current version."""
        return {'version': self.ps.model_version, 'model_args': self.initial_meta['model_args'], 'state': self.state,
                'param_names': self.param_names, 'tied': self.initial_meta['tied']}

    def initial_model_installed(self, buffer, nbytes):
        self.log("Received initial model and initialized optimizer on Parameter Server")

        # If multi-PS, broadcast the serialized initial model to other PS ranks using torch.distributed
        if self.enable_ps_allreduce and self.ps_rank == 0 and self.num_ps > 1:
            try:
                serialized_model_bytes = buffer.getvalue()
                self.log(f"PS rank 0: Broadcasting initial model ({len(serialized_model_bytes)/(1024*1024):.2f} MB) to other PS ranks ...")
                multi_ps.broadcast_initial_model(serialized_model_bytes)
                self.log("PS rank 0: Broadcast of initial model to other PS ranks completed.")
            except Exception as e:
                self.ps.fatal(f"PS rank 0: failed to broadcast the initial model to the other PS ranks: {e}")
                raise

        if not self.init_awaiting:
            self._set_phase(Phase.RECEIVING)
            self.log("Single worker detected. Skipping INIT_SENDING phase and switching directly to RECEIVING phase.")
            self.last_sync_time = time.time()
            self.ps.round_condition.notify_all()
        else:
            self._set_phase(Phase.INIT_SENDING)
            self.log("Switching to INIT_SENDING phase.")

    def initial_model_ready(self):
        return self.phase == Phase.INIT_SENDING

    def initial_model_acknowledged(self, rank):
        if self.phase != Phase.INIT_SENDING or rank not in self.init_awaiting:
            self.log(f"Notified that initial model (version {self.ps.model_version}) was received by worker {rank} "
                     f"(not awaited in phase {self.phase.name}).")
            return
        self.init_awaiting.discard(rank)
        self.log(f"Notified that initial model (version {self.ps.model_version}) was received by worker {rank}. "
                 f"Remaining workers: {len(self.init_awaiting)}")
        if not self.init_awaiting:
            self._initial_exchange_done()

    def _initial_exchange_done(self):
        self._set_phase(Phase.RECEIVING)
        self.log("All initial models sent and received. Switching to RECEIVING phase.")
        assert self.last_sync_time is None, "Last sync time should be None"
        self.last_sync_time = time.time()
        self.ps.init_condition.notify_all()
        self.ps.round_condition.notify_all()

    # ---- rounds (hooks called under the lock, except the decoders)
    def uploads_open(self):
        return self.phase == Phase.RECEIVING

    def should_sync(self):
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
            data = load_payload(buffer)
            grads = data['grads']
            big_steps = data['big_steps']
            version = data['model_version']
        return Upload(GRADIENTS, version, nbytes, grads, big_steps, raw)

    def pending(self, kind):
        """Uploads (fresh and stale) of the round being received."""
        return self.curr_update_size if self.phase == Phase.RECEIVING else 0

    def fresh(self, kind):
        return self.total_aggregated_worker_num

    def round_complete(self, kind):
        return self.phase == Phase.RECEIVING and len(self.round_uploads) >= self.ps.expected_workers()

    def check_upload(self, upload):
        if self.round_uploads.get(upload.rank) == upload.session:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "upload-twice",
                          f"ReceiveGradients: worker {upload.rank} (session {upload.session}) already uploaded in round "
                          f"{self.client_ps_round_counter + 1}")
        if len(upload.content) != len(self.params):
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "mismatch",
                          f"ReceiveGradients: worker {upload.rank} sent {len(upload.content)} pseudo-gradients, the "
                          f"model of this parameter server has {len(self.params)} parameters: the client trains "
                          f"another model")

    def add_upload(self, upload, stale):
        again = upload.rank in self.round_uploads   # a rank that joined again (restore) after its earlier upload
        if again:
            self.log(f"Round {self.client_ps_round_counter + 1}: worker {upload.rank} uploaded again after it joined "
                     f"again (session {upload.session}); its earlier upload stays in the round, this one is not "
                     f"applied")
        elif not stale:
            grads = upload.content
            if self.accumulated_grads is None:
                self.accumulated_grads = [g.float().clone() for g in grads]  # Convert to float32
            else:
                for acc_grad, grad in zip(self.accumulated_grads, grads):
                    acc_grad += grad.float()  # Convert to float32 before adding
            self.total_aggregated_worker_num += 1
            self.total_big_steps += upload.big_steps   # the big steps of the applied uploads only

        if not again:
            self.curr_update_size += 1
        self.round_uploads[upload.rank] = upload.session
        self.log(f"Received gradients (version {upload.version}) from worker. Current update size: {self.curr_update_size}/{self.ps.num_workers}. Big steps: {upload.big_steps}")
        return True   # a stale upload is part of the round: its sender waits for the round's parameters

    def aggregate(self, kind):
        """Mean of the fresh uploads, SGD step, optional all-reduce; switches to SENDING. Returns
        (aggregated workers, all-reduce seconds) for the telemetry."""
        self.round_participants = self.curr_update_size
        self.awaiting = dict(self.round_uploads)
        if self.total_aggregated_worker_num == 0:
            # only stale uploads: nothing to apply; their senders get the current parameters
            self.log(f"Round {self.client_ps_round_counter + 1}: no update of the current version among "
                     f"{self.curr_update_size} upload(s); serving the current parameters (version "
                     f"{self.ps.model_version}) without a model update. Switching to SENDING phase.")
            self._set_phase(Phase.SENDING)
            return 0, 0.0

        # Average the gradients based on the number of workers that have sent gradients
        self.log(f"Averaging gradients based on {self.total_aggregated_worker_num} workers")
        for grad in self.accumulated_grads:
            grad /= self.total_aggregated_worker_num

        # Apply gradients to the model; We do not average the gradients here
        for param, grad in zip(self.params, self.accumulated_grads):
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
            self._set_phase(Phase.ALLREDUCE_SYNC)
            self.log(f"Round {self.client_ps_round_counter}: triggering PS all-reduce sync.")
            all_reduce_start_time = time.time()
            try:
                self.perform_model_allreduce()
            except Exception as e:
                self.ps.fatal(f"PS rank {self.ps_rank}: all-reduce of round {self.client_ps_round_counter} with the "
                              f"other parameter servers failed (--ps_sync_timeout {self.ps_sync_timeout:g} s): {e}")
                raise
            all_reduce_end_time = time.time()
            self._set_phase(Phase.SENDING)
            allreduce_s = all_reduce_end_time - all_reduce_start_time
            self.log(f"PS all-reduce sync complete. Time taken: {allreduce_s:.2f} seconds. Switching to SENDING phase.")
        else:
            # Normal path: RECEIVING → SENDING
            self._set_phase(Phase.SENDING)
            self.log(f"Round {self.client_ps_round_counter}: local update only. Switching to SENDING phase.")

        self.ps._publish_version(copy.deepcopy(self.state))
        return self.total_aggregated_worker_num, allreduce_s

    def result_wait(self, kind):
        return None

    def result_ready(self, kind):
        return self.phase == Phase.SENDING

    def result_wait_expired(self, kind, rank, waited):
        pass

    def encode_result(self, kind):
        """The serialized parameters of the current version, encoded once per version and served to every client
        (issue #58, F36: before, every download encoded the state again under the lock). Tied tensors are sent once
        (``cast_state`` keeps GPT-2's tied embedding one tensor in bf16 with --use_low_precision; the codec lists
        aliases by name)."""
        version = self.ps.model_version
        if self._result is not None and self._result[0] == version:
            return self._result[1]
        if self.codec.enabled:
            buffer, stats = self.codec.encode_state(self.state, version, self.dtype)
            self.log(stats.encode_line("parameters"))
            payload = buffer.getvalue()
        else:
            payload = self.ps._serialize({
                'model_state': cast_state(self.state, self.dtype),
                'version': version
            })
        self._result = (version, payload)
        return payload

    def result_sent(self, session):
        pass

    def parameters_acknowledged(self, session):
        if self.phase != Phase.SENDING or self.awaiting.get(session.rank) != session.token:
            self.log(f"Notified that parameters (version {self.ps.model_version}) were received by worker "
                     f"{session.rank} (not a participant awaited in phase {self.phase.name}).")
            return
        del self.awaiting[session.rank]
        self.curr_update_size = len(self.awaiting)
        self.log(f"Notified that parameters (version {self.ps.model_version}) were received. Remaining updates: {self.curr_update_size}")
        if not self.awaiting:
            self._round_done()

    def _round_done(self):
        self.accumulated_grads = None
        self.total_big_steps = 0
        self.total_aggregated_worker_num = 0
        self.curr_update_size = 0
        self.round_uploads = {}
        self._set_phase(Phase.RECEIVING)
        self.log(f"All parameters sent and received. Switching back to RECEIVING phase. Time since last sync: {time.time() - self.last_sync_time:.2f}s")
        self.last_sync_time = time.time()
        self.ps.round_condition.notify_all()

    def expected_acks(self):
        return self.round_participants

    # ---- sessions: acknowledgements awaited, a rank released (dropped or joined again), the "waiting for" line
    def awaited_acks(self):
        if self.phase == Phase.INIT_SENDING:
            return {r: ("the initial model", self.phase_since) for r in self.init_awaiting}
        if self.phase == Phase.SENDING:
            return {r: (f"the parameters of round {self.client_ps_round_counter}", self.phase_since)
                    for r in self.awaiting}
        return {}

    def release(self, rank):
        """Under the lock: the phase no longer waits for ``rank`` (dropped, or joined again)."""
        if self.phase == Phase.INIT_SENDING and rank in self.init_awaiting:
            self.init_awaiting.discard(rank)
            if not self.init_awaiting:
                self._initial_exchange_done()
        elif self.phase == Phase.SENDING and rank in self.awaiting:
            del self.awaiting[rank]
            self.curr_update_size = len(self.awaiting)
            if not self.awaiting:
                self._round_done()
        elif rank in self.init_awaiting and self.phase == Phase.INIT_RECEIVING:
            pass   # still expected to download the initial model once it is in

    def wait_status(self):
        """What the PS waits for (None: not waiting for a client), without times."""
        if self.phase == Phase.INIT_RECEIVING:
            if self.ps_rank != 0:
                return "Initial model: waiting for the initial model from PS rank 0"
            return "Initial model: waiting for the initial model from worker 0"
        if self.phase == Phase.INIT_SENDING:
            return (f"Initial model: waiting for the acknowledgement of the initial model by workers "
                    f"{_ranks(self.init_awaiting)}")
        if self.phase == Phase.RECEIVING and self.curr_update_size > 0:
            missing = [r for r in range(self.ps.num_workers)
                       if r not in self.round_uploads and r not in self.ps.dead_ranks]
            return (f"Round {self.client_ps_round_counter + 1}: uploads from workers {_ranks(self.round_uploads)}, "
                    f"waiting for workers {_ranks(missing)}")
        if self.phase == Phase.SENDING:
            return (f"Round {self.client_ps_round_counter}: waiting for the acknowledgement of the parameters by "
                    f"workers {_ranks(self.awaiting)}")
        return None


class FinetuneRounds:
    """``--task_type finetune``: named pseudo-gradients (lora, hybrid_lora) averaged per parameter and subtracted
    from the global state; RAVAN states (ravan) averaged per ``lora_R_`` parameter. No phases: the model version
    counts the aggregations; ``--sync_mode sync`` makes an update request wait for its round (at most
    ``--round_wait`` seconds), ``async`` answers at once and the clients poll ``CheckSyncStatus``.

    The download of a gradient round carries the global values of the parameters the round's uploads named (LoRA:
    the adapters and the task head; hybrid LoRA: the parameters of the current phase), not the whole global state;
    the clients load exactly the parameters they uploaded."""

    detailed_log = False       # one line per upload and per aggregation (the harness goldens rely on it)
    counts_big_steps = False   # the finetuning uploads' big steps are not read
    serves_ravan = True
    ps_rank = 0                # multi-PS is pretraining-only (the CLI refuses its flags for finetuning)
    chunk_size = 1024 * 1024
    stats_interval = 60        # a "Server stats" line every minute

    def __init__(self, ps, use_low_precision=False, sync_mode='async', adaptation=None, round_wait=600.0):
        self.ps = ps
        self.log = ps.log_and_print
        # 'async': clients poll CheckSyncStatus (time-based). 'sync': clients sync every N big steps (client
        # --sync_mode sync); the PS answers SendUpdatedParameters / SendRavanUpdate only after the round that
        # the asking client contributed to has been aggregated, and discards stale uploads.
        self.sync_mode = sync_mode
        self.discards_stale = (sync_mode == 'sync')
        self.adaptation = adaptation
        self.round_wait = float(round_wait)
        self.initial_model_wait = self.round_wait   # SendInitialModel waits for worker 0's upload (the client tries once)
        self.log(f"Finetuning PS: sync_mode={sync_mode}" + (f", adaptation={adaptation}" if adaptation else ""))
        if use_low_precision:
            ps.logger.warning("--use_low_precision has no effect on the finetuning PS (states are sent as received)")

        # The uploads of the pending round, per kind, in arrival order: (rank, session, content) with content
        # {parameter name: pseudo-gradient} (GRADIENTS) or {parameter name: s_i * R_i} (RAVAN). The global model
        # state is ps.latest_model_state.
        self.uploads = {GRADIENTS: [], RAVAN: []}
        self.global_ravan_state = None
        self.initial_state = None   # the initial payload as worker 0 sent it (SendInitialModel)
        # Names of the gradient uploads: of the last aggregated round (and stale uploads since), and of the uploads
        # received since; a download carries the global values of their union
        self.names_result = {}
        self.names_pending = {}
        self.awaiting = {}          # rank -> (session, time the result was sent): acknowledgements awaited
        self._results = {}          # kind -> (key, serialized result): encoded once, served to every client

        self.should_sync_flag = False
        self.last_sync_time = time.time()
        threading.Thread(target=self._sync_timer, daemon=True).start()

    @staticmethod
    def rpc_threads(num_workers):
        # The sync-mode waits block in handler threads: one per client, plus its control calls, plus a margin
        return 2 * num_workers + 8

    def statistics(self):
        return {'accumulated_gradients': len(self.uploads[GRADIENTS]),
                'accumulated_ravan_states': len(self.uploads[RAVAN]),
                'has_global_ravan_state': self.global_ravan_state is not None}

    def compat(self):
        return {'task_type': 'finetune', 'adaptation': self.adaptation or '', 'payload_compression': 'off',
                'quantization_mode': ''}

    def cleanup(self):
        pass

    def round_label(self):
        return f"Round {self.ps.model_version + 1}"

    def _round_full(self):
        return any(uploads and len(uploads) >= self.ps.expected_workers() for uploads in self.uploads.values())

    def _sync_timer(self):
        while True:
            time.sleep(self.ps.sync_interval)
            with self.ps.lock:
                if self._round_full():
                    self.should_sync_flag = True
                    self.log("Sync timer triggered - setting should_sync=True")

    # ---- initial model (hooks called under the lock)
    def in_initial_exchange(self):
        return self.ps.latest_model_state is None

    def serves_initial_download(self):
        return True   # a late client downloads the initial model (with the current version)

    def check_initial_upload(self):
        if self.ps.latest_model_state is not None:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, "phase",
                          f"ReceiveInitialModel: this parameter server already has a model (version "
                          f"{self.ps.model_version})")

    def install_initial_model(self, payload):
        """Returns the global state of the payload's version: a copy of the uploaded state, tied aliases sharing
        their canonical tensor (one copy of GPT-2's embedding, updated with it)."""
        tied = payload['tied']
        self.initial_state = payload
        state = {k: (None if k in tied else v.clone()) for k, v in retie(payload['state'], tied).items()}
        return retie(state, tied)

    def initial_payload(self):
        """SendInitialModel: the initial model as worker 0 sent it, with the current version."""
        return dict(self.initial_state, version=self.ps.model_version)

    def initial_model_installed(self, buffer, nbytes):
        self.log(f"Received initial model ({nbytes / MB:.2f}MB) with {len(self.ps.latest_model_state)} parameters")

    def initial_model_ready(self):
        return self.ps.latest_model_state is not None

    def initial_model_acknowledged(self, rank):
        pass

    # ---- rounds (hooks called under the lock, except the decoders)
    def uploads_open(self):
        return True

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
        data = load_payload(buffer)
        if 'names' not in data:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, "mismatch",
                          "ReceiveGradients: gradient payload without 'names': this PS needs the client to send "
                          "the parameter name of every pseudo-gradient")
        return Upload(GRADIENTS, data['model_version'], nbytes, dict(zip(data['names'], data['grads'])))

    def decode_ravan_state(self, buffer, nbytes):
        data = load_payload(buffer)
        return Upload(RAVAN, data['version'], nbytes, data['ravan_state'])

    def pending(self, kind):
        return len(self.uploads[kind])

    fresh = pending   # stale uploads never join a finetuning round

    def round_complete(self, kind):
        return len(self.uploads[kind]) >= self.ps.expected_workers()

    def check_upload(self, upload):
        pass

    def add_upload(self, upload, stale):
        if upload.kind == GRADIENTS:
            self.names_pending.update(dict.fromkeys(upload.content))
        if stale:
            return False   # its sender fetches the current state
        uploads = self.uploads[upload.kind]
        if self.sync_mode == 'sync':
            for i, (rank, session, _) in enumerate(uploads):
                if session == upload.session:
                    # its update request expired (--round_wait) and it trained on: the new upload supersedes
                    uploads[i] = (rank, session, upload.content)
                    self.ps.logger.warning(f"Round {self.ps.model_version + 1}: worker {rank} uploaded again before "
                                           f"the round was aggregated; its new upload replaces the pending one")
                    return False
        uploads.append((upload.rank, upload.session, upload.content))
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
        uploads = [content for _, _, content in self.uploads[kind]]
        workers = len(uploads)
        if kind == GRADIENTS:
            self._apply_pseudo_gradients(uploads)
            self.names_result, self.names_pending = self.names_pending, {}
        else:
            self._aggregate_ravan_states(uploads)
        self.uploads[kind].clear()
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

    def result_wait(self, kind):
        return self.round_wait if self.sync_mode == 'sync' else None

    def result_ready(self, kind):
        if self.sync_mode != 'sync':
            return True
        if kind == GRADIENTS:
            return not self.uploads[GRADIENTS]
        return not self.uploads[RAVAN] and self.global_ravan_state is not None

    def result_wait_expired(self, kind, rank, waited):
        uploaded = [r for r, _, _ in self.uploads[kind]]
        missing = [r for r in range(self.ps.num_workers) if r not in uploaded and r not in self.ps.dead_ranks]
        what = "parameters" if kind == GRADIENTS else "RAVAN update"
        self.ps.logger.warning(
            f"Sync mode: worker {rank} waited {waited:.0f}s (--round_wait) for round {self.ps.model_version + 1} to "
            f"complete; uploads from workers {_ranks(uploaded)}, missing workers {_ranks(missing)}; sending the "
            f"current {what} (version {self.ps.model_version})"
        )

    def encode_result(self, kind):
        """The serialized result of the last round of ``kind`` (None: nothing to send yet), encoded once per version
        (and, for gradients, per set of named parameters) and served to every client (issue #58, F36)."""
        if kind == GRADIENTS:
            state = self.ps.latest_model_state
            if state is None:
                return None
            # the global values of the parameters the uploads named (not the whole global state)
            names = dict(self.names_result)
            names.update(self.names_pending)
            key = (self.ps.model_version, id(state), tuple(sorted(names)))
            if self._results.get(GRADIENTS, (None,))[0] != key:
                self._results[GRADIENTS] = (key, self.ps._serialize(
                    {'model_state': {n: state[n] for n in names if n in state}, 'version': self.ps.model_version}))
            return self._results[GRADIENTS][1]
        if self.global_ravan_state is None:
            return None
        self.log(f"Sending RAVAN update with {len(self.global_ravan_state)} parameters, "
                 f"version: {self.ps.model_version}")
        key = (self.ps.model_version, id(self.global_ravan_state))
        if self._results.get(RAVAN, (None,))[0] != key:
            self._results[RAVAN] = (key, self.ps._serialize({'ravan_state': self.global_ravan_state,
                                                             'version': self.ps.model_version}))
        return self._results[RAVAN][1]

    def result_sent(self, session):
        self.awaiting[session.rank] = (session.token, time.time())

    def parameters_acknowledged(self, session):
        if self.awaiting.get(session.rank, (None,))[0] == session.token:
            del self.awaiting[session.rank]

    def expected_acks(self):
        return self.ps.expected_workers()

    # ---- sessions: acknowledgements awaited, a rank released (dropped or joined again), the "waiting for" line
    def awaited_acks(self):
        return {r: (f"the update of version {self.ps.model_version}", since) for r, (_, since) in self.awaiting.items()}

    def release(self, rank):
        self.awaiting.pop(rank, None)

    def wait_status(self):
        if self.ps.latest_model_state is None:
            return "Initial model: waiting for the initial model from worker 0"
        parts = []
        for kind in (GRADIENTS, RAVAN):
            if self.uploads[kind]:
                uploaded = [r for r, _, _ in self.uploads[kind]]
                missing = [r for r in range(self.ps.num_workers) if r not in uploaded and r not in self.ps.dead_ranks]
                parts.append(f"Round {self.ps.model_version + 1}: {kind} from workers {_ranks(uploaded)}, "
                             f"waiting for workers {_ranks(missing)}")
        if self.awaiting:
            parts.append(f"waiting for the acknowledgement of workers {_ranks(self.awaiting)}")
        return "; ".join(parts) or None


# Multi-PS all-reduce is pretraining-only infrastructure: these flags are accepted only with
# --task_type pretrain (finetuning tasks decide their own aggregation strategy).
# --task_type finetune serves named pseudo-gradients (lora / hybrid_lora) and RAVAN states (ravan)
# through FinetuneRounds; --sync_mode, --adaptation and --round_wait belong to it.
FINETUNE_ONLY = ('sync_mode', 'adaptation', 'round_wait')
MULTI_PS_DEFAULTS = {
    'ps_rank': 0,
    'num_ps': 1,
    'ps_sync_interval': 1,
    'dist_master_addr': 'localhost',
    'dist_master_port': 29500,
    'ps_sync_timeout': 1800.0,
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parameter Server")
    parser.add_argument('--rpc_master_port', type=int, default=4242, help='Port of the RPC master node (the parameter server).')
    parser.add_argument('--rpc_num_workers', type=int, default=1, help='Number of workers for training, excluding the parameter server. A client joins with --rpc_worker_rank in [0, rpc_num_workers); other ranks are refused.')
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
    parser.add_argument('--ack_timeout', type=float, default=600.0, metavar='SECONDS',
                        help="Acknowledgement timeout (default 600; 0 = off): a client that has not acknowledged the "
                             "initial model, a round's parameters (or, finetuning, an update) within this many seconds is "
                             "dropped: logged by rank ('worker k (session ...) did not acknowledge ... within N s; "
                             "dropped'), the round goes on without it and the next rounds expect the remaining workers "
                             "only. A dropped client comes back with --restore_from_failure (or --ps_reconnect).")
    parser.add_argument('--log_folder', type=str, default='runs_ps', help='Parent folder of the PS logs; the log goes to <log_folder>/<rpc_master_port>/parameter_server.log.')
    parser.add_argument('--use_low_precision', action='store_true', help='Use low precision (BF16) for gradient and parameter communication. Not with --payload_compression.')
    parser.add_argument('--payload_compression', choices=list(PAYLOAD_COMPRESSION_MODES), default='off',
                        help='Compression of the per-round payloads (gradients in, parameters out); the clients must use the same '
                             'setting (a client with another one is refused when it joins). off (default): torch.save payloads; '
                             'quant: min-max quantisation; quant_huffman: quantisation + Huffman coding.')
    parser.add_argument('--quantization_mode', choices=list(QUANTIZATION_MODES), default='minmax_uint16',
                        help='Quantisation of --payload_compression quant / quant_huffman (default minmax_uint16).')
    parser.add_argument('--enable_stats_upload', action='store_true',
                        help='Write the per-round PS telemetry (contract v2.1, role ps: round, aggregated_workers, bytes_in, '
                             'bytes_out, allreduce_ms, comp_ratio, stale_updates, dropped_workers; docs/telemetry.md) to InfluxDB (GDLT_INFLUX_URL/ORG/TOKEN/BUCKET, fallback VIS_INFLUX_*; refused at start-up when they are missing). '
                             'Site tag: GDLT_SITE (default the hostname).')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Run tag of the PS telemetry: the clients\' base run name (without --run_name_suffix). Default: '
                             'GDLT_RUN_NAME, else ps-<port>.')
    parser.add_argument('--task_type', type=str, choices=['pretrain', 'finetune'], default='pretrain',
                        help='Task type of the clients (default: pretrain; a client of the other task type is refused when '
                             'it joins). The multi-PS flags (--num_ps, --ps_rank, --ps_sync_interval, --ps_sync_timeout, '
                             '--dist_master_addr, --dist_master_port) are accepted only with pretrain: multi-PS all-reduce is '
                             'pretraining-only infrastructure; finetuning tasks decide their own aggregation strategy.')
    # Finetuning PS arguments (--task_type finetune only)
    parser.add_argument('--sync_mode', type=str, choices=['async', 'sync'], default=None,
                        help="Finetuning PS only (default async): 'async' = clients poll CheckSyncStatus (time-based, "
                             "--sync_seconds); 'sync' = clients sync every N big steps (client --sync_mode sync --sync_steps N) "
                             "and the PS answers an update request only after the round is aggregated.")
    parser.add_argument('--adaptation', type=str, choices=['lora', 'ravan', 'hybrid_lora'], default=None,
                        help='Finetuning PS only: the adapter of the clients (logged; when given, a client with another '
                             'adaptation is refused when it joins). The finetuning PS serves named pseudo-gradients (lora, '
                             'hybrid_lora) and RAVAN states (ravan).')
    parser.add_argument('--round_wait', type=float, default=None, metavar='SECONDS',
                        help="Finetuning PS, --sync_mode sync only (default 600): how long an update request waits for "
                             "its round to be aggregated. When it expires the PS logs a warning with the missing workers "
                             "and sends the current state; the client's next upload replaces its pending one.")
    # Distributed PS arguments (pretraining only; defaults in MULTI_PS_DEFAULTS, None = not given)
    parser.add_argument('--ps_rank', type=int, default=None, help='Rank of this PS in distributed group (0, 1, 2, ...)')
    parser.add_argument('--num_ps', type=int, default=None, help='Total number of PSs in the system')
    parser.add_argument('--ps_sync_interval', type=int, default=None, help='Perform PS all-reduce every N client-PS rounds')
    parser.add_argument('--ps_sync_timeout', type=float, default=None, metavar='SECONDS',
                        help='Multi-PS (default 1800): how long a PS waits for the other parameter servers at an all-reduce '
                             '(and for the initial model from PS rank 0). When it expires the PS logs the error and stops '
                             'instead of hanging.')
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
    if args.use_low_precision and args.payload_compression != 'off':
        parser.error(f"--payload_compression {args.payload_compression} quantises float32 payloads; it cannot be "
                     f"combined with --use_low_precision (the clients refuse the same combination)")
    if args.enable_stats_upload:
        from client.utils.telemetry import INFLUX_KEYS, influx_settings
        values, _ = influx_settings()
        missing = [f"GDLT_INFLUX_{k}" for k in INFLUX_KEYS if not values[k]]
        if missing:
            parser.error(f"--enable_stats_upload needs the InfluxDB settings GDLT_INFLUX_URL, GDLT_INFLUX_ORG, "
                         f"GDLT_INFLUX_TOKEN and GDLT_INFLUX_BUCKET (or the older VIS_INFLUX_*) in the environment: "
                         f"{', '.join(missing)} missing (docs/telemetry.md)")
    given_ft = [f"--{name}" for name in FINETUNE_ONLY if getattr(args, name) is not None]
    if given_ft and args.task_type != 'finetune':
        parser.error(f"{', '.join(given_ft)}: accepted only with --task_type finetune (got --task_type {args.task_type}).")
    for name, default in MULTI_PS_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.sync_mode is None:
        args.sync_mode = 'async'
    if args.round_wait is None:
        args.round_wait = 600.0
    if args.rpc_num_workers < 1:
        parser.error(f"--rpc_num_workers: must be >= 1 (got {args.rpc_num_workers})")
    for name in ('round_timeout', 'ack_timeout', 'round_wait', 'ps_sync_timeout'):
        if getattr(args, name) < 0:
            parser.error(f"--{name}: must be >= 0 seconds (got {getattr(args, name):g})"
                         + ("; 0 turns it off" if name in ('round_timeout', 'ack_timeout') else ""))
    if args.round_timeout > 0 and args.num_ps > 1:
        parser.error("--round_timeout: not supported with --num_ps > 1 (the parameter servers all-reduce after the same "
                     "number of rounds, and timed-out rounds would make their round counts differ)")
    if args.round_timeout > 0 and args.task_type == 'finetune' and args.sync_mode != 'sync':
        parser.error("--round_timeout: the finetuning PS needs --sync_mode sync (in async mode it answers update "
                     "requests without waiting for a round)")
    return args

def serve(rpc_master_port, rpc_num_workers, sync_interval, log_folder, use_low_precision=False, task_type='pretrain',
          telemetry=None, round_timeout=0.0, ack_timeout=600.0, **task_options):
    """Run the PS of ``task_type`` until it is stopped; returns the exit code (1: the port could not be bound).
    ``task_options``: the keyword arguments of ``PretrainRounds`` (multi-PS, payload compression) or
    ``FinetuneRounds`` (sync_mode, adaptation, round_wait). A fatal error (multi-PS) ends the process with code 1."""
    parameter_server = ParameterServer(rpc_num_workers, sync_interval, log_folder, use_low_precision, task_type,
                                       telemetry=telemetry, round_timeout=round_timeout, ack_timeout=ack_timeout,
                                       **task_options)
    # grpc.so_reuseport 0: a second PS on a busy port fails to bind instead of sharing the port (and the clients)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=parameter_server.rounds.rpc_threads(rpc_num_workers)),
                         options=[('grpc.so_reuseport', 0)])
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(parameter_server, server)
    address = f'[::]:{rpc_master_port}'
    try:
        bound = server.add_insecure_port(address)
        bind_error = ""
    except RuntimeError as e:
        bound, bind_error = 0, f" ({e})"
    if not bound:
        parameter_server.logger.error(
            f"Parameter server cannot listen on {address}: the port is in use (another parameter server?) or not "
            f"available{bind_error}")
        parameter_server.rounds.cleanup()
        if telemetry is not None:
            telemetry.close()
        return 1
    parameter_server.log_and_print(f"Parameter server starting on {address} (protocol version {PROTOCOL_VERSION}, "
                                   f"id {parameter_server.ps_id}, ack timeout "
                                   f"{parameter_server.ack_timeout:g}s)")

    stats_interval = parameter_server.rounds.stats_interval
    threading.Thread(target=parameter_server.monitor, daemon=True).start()
    try:
        server.start()
        while not parameter_server.stopping.wait(timeout=stats_interval or 60):
            if stats_interval is not None:
                parameter_server.log_and_print(f"Server stats: {parameter_server.statistics()}")
    except KeyboardInterrupt:
        parameter_server.log_and_print("Shutting down parameter server...")
        server.stop(0)
    finally:
        if parameter_server.fatal_error is not None:
            # a failed collective may leave handler threads blocked in torch.distributed: stop without waiting
            server.stop(0)
            if telemetry is not None:
                telemetry.close()
            logging.shutdown()
            sys.stdout.flush()
            os._exit(1)
        parameter_server.stopping.set()
        parameter_server.rounds.cleanup()
        if telemetry is not None:
            telemetry.close()
    return 0

def main():
    args = parse_arguments()
    args.log_folder = os.path.join(args.log_folder, str(args.rpc_master_port))
    telemetry = None
    if args.enable_stats_upload:
        from client.utils.telemetry import ps_exporter_from_args
        telemetry = ps_exporter_from_args(args, args.task_type,
                                          args.adaptation if args.task_type == 'finetune' else 'none')
    if args.task_type == 'finetune':
        task_options = dict(sync_mode=args.sync_mode, adaptation=args.adaptation, round_wait=args.round_wait)
    else:
        task_options = dict(ps_rank=args.ps_rank, num_ps=args.num_ps, ps_sync_interval=args.ps_sync_interval,
                            master_addr=args.dist_master_addr, master_port=args.dist_master_port,
                            payload_compression=args.payload_compression, quantization_mode=args.quantization_mode,
                            ps_sync_timeout=args.ps_sync_timeout)
    sys.exit(serve(args.rpc_master_port, args.rpc_num_workers, args.sync_interval, args.log_folder,
                   args.use_low_precision, task_type=args.task_type, telemetry=telemetry,
                   round_timeout=args.round_timeout, ack_timeout=args.ack_timeout, **task_options))

if __name__ == "__main__":
    main()
