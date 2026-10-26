"""gRPC client of the parameter server (protocol version 2, ``shared/grpc_parameter_server/parameter_server.proto``).

* ``connect()`` is a hard check: it fails after ``CONNECT_TIMEOUT`` seconds with the address in the message.
* ``join()`` (``NegotiateInitialUpload``) sends the rank, task type, adaptation and payload compression; the PS
  refuses a mismatch by name and hands out the session that every later request carries.
* Every RPC has a deadline: ``CONTROL_RPC_TIMEOUT`` for the control calls, ``rpc_timeout`` (``--rpc_timeout``) for
  the payload calls (a sync-mode download waits for the round). A call that runs longer than ``WAIT_LOG_AFTER``
  seconds is logged every ``WAIT_LOG_EVERY`` seconds with the RPC and the address.
* A failed call raises a ``ParameterServerError`` whose message is one line: ``PSUnavailable`` (``parameter server
  <addr>:<port> unreachable during <rpc>: <status>``), ``PSRefused`` (the PS refused the request; ``restarted`` when
  the session belongs to an earlier PS process) or ``PSTimeout``. No call is retried here; ``--ps_reconnect``
  (``client/sync_manager.py``) reconnects and joins again.
* Payloads are ``torch.save`` dicts of tensors and plain values, loaded with ``weights_only=True``; the initial
  model is ``shared/model_payload.py``'s payload (a state dict, never a pickled module).
"""
import io
import threading
import time
from contextlib import contextmanager
from typing import NamedTuple

import grpc
import torch

import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
from client.utils.config import (CONNECT_TIMEOUT, CONTROL_RPC_TIMEOUT, PROTOCOL_VERSION, WAIT_LOG_AFTER,
                                 WAIT_LOG_EVERY)
from shared.compression import PayloadCodec
from shared.config import GRPC_CHUNK_SIZE
from shared.model_payload import check_initial_payload, load_payload

REFUSAL_KEY = "gdlt-refusal"   # trailing metadata of a PS refusal: its reason

JOIN_INITIAL = parameter_server_pb2.JOIN_INITIAL
JOIN_RESTORE = parameter_server_pb2.JOIN_RESTORE
JOIN_RECONNECT = parameter_server_pb2.JOIN_RECONNECT
UPLOAD_INITIAL = parameter_server_pb2.UPLOAD_INITIAL
DOWNLOAD_INITIAL = parameter_server_pb2.DOWNLOAD_INITIAL
DOWNLOAD_LATEST = parameter_server_pb2.DOWNLOAD_LATEST


class ParameterServerError(Exception):
    """A call to the parameter server failed; the message is one line for the user."""


class PSUnavailable(ParameterServerError):
    """The parameter server cannot be reached (connection refused or lost)."""


class PSTimeout(ParameterServerError):
    """A call to the parameter server exceeded its deadline."""


class PSRefused(ParameterServerError):
    """The parameter server refused the request; ``reason`` is its short reason (``restarted``, ``dropped``,
    ``rank``, ``duplicate``, ``mismatch``, ``protocol``, ...)."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason

    @property
    def restarted(self):
        return self.reason == "restarted"


class JoinResult(NamedTuple):
    action: int           # UPLOAD_INITIAL | DOWNLOAD_INITIAL | DOWNLOAD_LATEST
    session: str
    has_model: bool
    model_version: int
    ps_id: str


class ParameterClient:
    def __init__(self, grpc_address, grpc_port, use_low_precision=False,
                 payload_compression="off", quantization_mode="minmax_uint16", *, worker_rank=0,
                 rpc_timeout=1800.0, logger=None):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.target = f"{grpc_address}:{grpc_port}"
        self.stub = None
        self.channel = None
        self.worker_rank = worker_rank
        self.session = ""           # handed out by join()
        self.rpc_timeout = float(rpc_timeout)
        self.logger = logger
        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32
        # Payload compression of the per-round exchange (shared/compression; "off" = the torch.save payloads)
        self.codec = PayloadCodec(payload_compression, quantization_mode)
        if self.codec.enabled and use_low_precision:
            raise ValueError("--payload_compression quantises float32 payloads; it cannot be combined with --use_low_precision")
        self.last_send_stats = None     # CompressionStats of the last send_gradients (None when off)
        self.last_receive_stats = None  # CompressionStats of the last get_updated_parameters (None when off)
        # Wall-clock marks (time.time()) of the last round trip, for the telemetry timing phases:
        # send_start (before serialisation), send_end (upload RPC returned), first_chunk (first byte of the
        # update), recv_end (update parsed and acknowledged)
        self.last_timing = {}
        self._join_info = None          # the task fields of the first join (reused by a reconnect)

        self.total_data_sent = 0
        self.total_data_received = 0

        # Calls in flight (watched by a daemon thread that logs long waits)
        self._calls = {}
        self._calls_lock = threading.Lock()
        self._closed = threading.Event()
        self._watchdog = None

    # ---- messages
    def _say(self, message):
        print(message, flush=True)
        if self.logger is not None:
            self.logger.info(message)

    # ---- connection
    def connect(self, timeout=CONNECT_TIMEOUT, quiet=False):
        """Open the channel and wait until the PS accepts the connection; ``PSUnavailable`` after ``timeout``
        seconds (the address and the port in the message)."""
        self.channel = grpc.insecure_channel(self.target)
        ready = grpc.channel_ready_future(self.channel)
        start = time.time()
        next_line = WAIT_LOG_AFTER
        while True:
            remaining = timeout - (time.time() - start)
            try:
                ready.result(timeout=max(min(5.0, remaining), 0.0))
                break
            except grpc.FutureTimeoutError:
                waited = time.time() - start
                if waited >= timeout:
                    ready.cancel()
                    self.channel.close()
                    self.channel = None
                    raise PSUnavailable(
                        f"parameter server {self.target} unreachable: no connection within {timeout:g} s (is it "
                        f"running, and are --rpc_master_addr and --rpc_master_port right?)") from None
                if not quiet and waited >= next_line:
                    next_line += WAIT_LOG_AFTER
                    self._say(f"Waiting for the parameter server {self.target} to accept the connection "
                              f"({waited:.0f} s of {timeout:g} s)")
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
        if not quiet:
            print("Channel established successfully.")
        if self._watchdog is None:
            self._watchdog = threading.Thread(target=self._watch_calls, daemon=True)
            self._watchdog.start()

    def reconnect(self, budget):
        """Wait up to ``budget`` seconds for the PS to accept a connection again (a fresh channel every 10 s, a
        line every minute); ``PSUnavailable`` when it does not."""
        self._close_channel()
        start = last_line = time.time()
        while True:
            remaining = budget - (time.time() - start)
            if remaining <= 0:
                raise PSUnavailable(f"parameter server {self.target} still unreachable after {budget:g} s "
                                    f"(--ps_reconnect)")
            try:
                self.connect(timeout=min(10.0, remaining), quiet=True)
                self._say(f"Parameter server {self.target} answers again after {time.time() - start:.0f} s")
                return
            except PSUnavailable:
                if time.time() - last_line >= WAIT_LOG_EVERY:
                    last_line = time.time()
                    self._say(f"Still waiting for the parameter server {self.target}: {last_line - start:.0f} s of "
                              f"{budget:g} s (--ps_reconnect)")

    def _close_channel(self):
        if self.channel is not None:
            self.channel.close()
        self.channel = None
        self.stub = None
        self.session = ""

    def close(self):
        self._closed.set()
        self._close_channel()

    # ---- calls: deadlines, errors, long waits
    @contextmanager
    def _watch(self, rpc):
        entry = {"rpc": rpc, "start": time.time(), "logged": None}
        with self._calls_lock:
            self._calls[id(entry)] = entry
        try:
            yield
        finally:
            with self._calls_lock:
                self._calls.pop(id(entry), None)

    def _watch_calls(self):
        """Daemon thread: a call that runs longer than WAIT_LOG_AFTER s is logged every WAIT_LOG_EVERY s."""
        while not self._closed.wait(5.0):
            now = time.time()
            with self._calls_lock:
                entries = list(self._calls.values())
            for entry in entries:
                waited = now - entry["start"]
                if waited >= WAIT_LOG_AFTER and (entry["logged"] is None or now - entry["logged"] >= WAIT_LOG_EVERY):
                    entry["logged"] = now
                    self._say(f"Waiting for the parameter server {self.target}: {entry['rpc']} running for "
                              f"{waited:.0f} s")

    def _error(self, rpc, error, timeout):
        """The ``ParameterServerError`` of a failed call."""
        code = error.code() if hasattr(error, "code") else None
        details = (error.details() if hasattr(error, "details") else "") or ""
        metadata = {}
        try:
            metadata = dict(error.trailing_metadata() or ())
        except Exception:
            pass
        reason = metadata.get(REFUSAL_KEY)
        name = code.name if code is not None else "error"
        if reason:
            return PSRefused(reason, f"parameter server {self.target} refused {rpc}: {details}")
        if code == grpc.StatusCode.UNAVAILABLE:
            return PSUnavailable(f"parameter server {self.target} unreachable during {rpc}: {name}: {details}")
        if code == grpc.StatusCode.DEADLINE_EXCEEDED:
            return PSTimeout(f"parameter server {self.target}: no answer to {rpc} within {timeout:g} s "
                             f"(DEADLINE_EXCEEDED; --rpc_timeout for the payload calls)")
        return ParameterServerError(f"parameter server {self.target}: {rpc} failed: {name}: {details}")

    def _call(self, rpc, call, timeout):
        """Run ``call(timeout)`` (one RPC exchange); a gRPC error becomes a ``ParameterServerError``."""
        if self.stub is None:
            raise PSUnavailable(f"parameter server {self.target}: not connected ({rpc})")
        with self._watch(rpc):
            try:
                return call(timeout)
            except grpc.RpcError as e:
                raise self._error(rpc, e, timeout) from None

    def _request(self):
        return parameter_server_pb2.ClientRequest(worker_rank=self.worker_rank, session=self.session)

    def _stream_chunks(self, payload, message_type, field, **first_fields):
        """The request stream of an upload RPC: ``message_type(field=...)`` messages of ``GRPC_CHUNK_SIZE`` bytes;
        the first one carries the identity (and ``first_fields``)."""
        identity = dict(worker_rank=self.worker_rank, session=self.session, **first_fields)
        for i in range(0, max(len(payload), 1), GRPC_CHUNK_SIZE):
            extra = identity if i == 0 else {}
            yield message_type(**{field: payload[i:i + GRPC_CHUNK_SIZE]}, **extra)

    def _receive(self, responses, field, mark_first_chunk=True):
        """The ``field`` bytes of a streamed reply concatenated into a buffer seeked to 0; ``mark_first_chunk``
        records the arrival of the first chunk in ``last_timing["first_chunk"]`` (telemetry)."""
        buffer = io.BytesIO()
        for response in responses:
            if mark_first_chunk:
                self.last_timing.setdefault("first_chunk", time.time())
            buffer.write(getattr(response, field))
        buffer.seek(0)
        return buffer

    # ---- join (protocol version 2)
    def join(self, kind=JOIN_INITIAL, *, task_type=None, adaptation=None, num_workers=None):
        """``NegotiateInitialUpload``: the PS checks the rank and the settings and hands out the session. The task
        fields of the first join are kept for later joins (``JOIN_RECONNECT``). Returns a ``JoinResult``."""
        if task_type is not None:
            self._join_info = dict(task_type=task_type, adaptation=adaptation or "", num_workers=num_workers or 0)
        info = self._join_info or dict(task_type="", adaptation="", num_workers=0)
        request = parameter_server_pb2.NegotiationRequest(
            worker_rank=self.worker_rank, protocol_version=PROTOCOL_VERSION, join=kind,
            payload_compression=self.codec.mode, quantization_mode=self.codec.quantization_mode,
            use_low_precision=self.use_low_precision, **info)
        self.session = ""
        response = self._call("NegotiateInitialUpload (join)",
                              lambda t: self.stub.NegotiateInitialUpload(request, timeout=t), CONTROL_RPC_TIMEOUT)
        if response.protocol_version != PROTOCOL_VERSION or not response.session:
            raise ParameterServerError(
                f"parameter server {self.target} speaks protocol version {response.protocol_version or 1}, this "
                f"client version {PROTOCOL_VERSION}: run the clients and the parameter server from the same version "
                f"of the code")
        self.session = response.session
        return JoinResult(response.action, response.session, response.has_model, response.model_version,
                          response.ps_id)

    # ---- per-round exchange
    def _serialize_gradients(self, grads, big_steps, model_version, names=None):
        if self.codec.enabled:
            if names is not None:
                raise ValueError("--payload_compression is not supported for named (finetuning) gradients")
            buffer, self.last_send_stats = self.codec.encode_gradients(grads, big_steps, model_version, self.dtype)
            return buffer, buffer.getvalue()
        payload = {
            'grads': [g.to(self.dtype) for g in grads],
            'big_steps': big_steps,
            'model_version': model_version
        }
        if names is not None:
            # finetuning: the parameter name of every tensor; the finetuning PS applies each delta by name
            payload['names'] = list(names)
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer, buffer.getvalue()

    def send_gradients(self, grads, big_steps, model_version, names=None):
        self.last_timing = {"send_start": time.time()}
        buffer, serialized_grads = self._serialize_gradients(grads, big_steps, model_version, names)
        self._call(
            "ReceiveGradients (send gradients)",
            lambda t: self.stub.ReceiveGradients(
                self._stream_chunks(serialized_grads, parameter_server_pb2.GradientRequest, "gradient_chunk"),
                timeout=t),
            self.rpc_timeout,
        )
        self.last_timing["send_end"] = time.time()

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def _load_parameters(self, buffer):
        """Parse a SendUpdatedParameters payload (buffer seeked to 0); _unpack_parameters finishes it."""
        if self.codec.enabled:
            return buffer   # decoded in _unpack_parameters, after the notification (as on CommOpt-multi-ps)
        return load_payload(buffer)

    def _unpack_parameters(self, data):
        """(updated_params, version) from what _load_parameters returned."""
        if self.codec.enabled:
            updated_params, version, self.last_receive_stats = self.codec.decode_state(data, self.dtype)
            return updated_params, version
        # Convert parameters back to float32
        updated_params = {k: v.float() for k, v in data['model_state'].items()}
        return updated_params, data['version']

    def _notify(self, rpc, method):
        self._call(rpc, lambda t: method(self._request(), timeout=t), CONTROL_RPC_TIMEOUT)

    def get_updated_parameters(self):
        def receive(timeout):
            buffer = self._receive(self.stub.SendUpdatedParameters(self._request(), timeout=timeout),
                                   "parameter_chunk")
            return buffer, self._load_parameters(buffer)

        buffer, data = self._call("SendUpdatedParameters (get updated parameters)", receive, self.rpc_timeout)
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_received += data_size

        # Notify the server that parameters were received successfully
        self._notify("NotifyParametersReceived", self.stub.NotifyParametersReceived)

        updated_params, version = self._unpack_parameters(data)
        self.last_timing["recv_end"] = time.time()

        return updated_params, version, data_size

    def send_ravan_state(self, ravan_state, big_steps, version):
        """Send a RAVAN state (the products s_i * R_i of the trainable R parameters) to the finetuning PS
        (``ReceiveRavanState``); returns the payload size in MB."""
        self.last_timing = {"send_start": time.time()}
        buffer = io.BytesIO()
        torch.save({
            'ravan_state': {k: v.to(self.dtype) for k, v in ravan_state.items()},
            'big_steps': big_steps,
            'version': version
        }, buffer)
        serialized_state = buffer.getvalue()

        self._call(
            "ReceiveRavanState (send the RAVAN state)",
            lambda t: self.stub.ReceiveRavanState(
                self._stream_chunks(serialized_state, parameter_server_pb2.RavanStateChunk, "payload"), timeout=t),
            self.rpc_timeout,
        )
        self.last_timing["send_end"] = time.time()

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_ravan_update(self):
        """Receive the aggregated RAVAN state (``SendRavanUpdate``); returns (state, version, size in MB)."""
        def receive(timeout):
            buffer = self._receive(self.stub.SendRavanUpdate(self._request(), timeout=timeout), "payload")
            return buffer, load_payload(buffer)

        buffer, data = self._call("SendRavanUpdate (get the RAVAN update)", receive, self.rpc_timeout)
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_received += data_size

        # Notify the server that the update was received successfully
        self._notify("NotifyParametersReceived", self.stub.NotifyParametersReceived)
        self.last_timing["recv_end"] = time.time()

        return data['ravan_state'], data['version'], data_size

    def check_sync_status(self):
        # The pretraining PS answers only in its RECEIVING phase (it may wait for a round's downloads first): the
        # payload deadline, not the control one
        return self._call(
            "CheckSyncStatus",
            lambda t: self.stub.CheckSyncStatus(self._request(), timeout=t).should_sync,
            self.rpc_timeout,
        )

    # ---- initial model and restore
    def get_latest_model_state(self):
        def receive(timeout):
            buffer = self._receive(self.stub.GetLatestModelState(self._request(), timeout=timeout),
                                   "state_chunk", mark_first_chunk=False)
            return buffer, load_payload(buffer)

        buffer, state_data = self._call("GetLatestModelState (get latest model state)", receive, self.rpc_timeout)
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_received += data_size

        # Notify the server that the model state was received successfully
        self._notify("NotifyModelStateReceived", self.stub.NotifyModelStateReceived)

        return state_data['model_state'], state_data['version'], data_size

    def send_initial_model(self, payload):
        """Upload the initial model: ``payload`` from ``shared.model_payload.initial_model_payload`` (a state dict,
        the parameter names, the tied tensors, the model arguments, the version)."""
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        serialized_model = buffer.getvalue()

        self._call(
            "ReceiveInitialModel (send initial model)",
            lambda t: self.stub.ReceiveInitialModel(
                self._stream_chunks(serialized_model, parameter_server_pb2.ModelRequest, "model_chunk",
                                    version=payload["version"]), timeout=t),
            self.rpc_timeout,
        )

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_initial_model(self):
        """Download the initial model: (payload, version, size in MB); the payload's ``state`` goes into the model
        the client built from its own configuration."""
        def receive(timeout):
            buffer = self._receive(self.stub.SendInitialModel(self._request(), timeout=timeout),
                                   "model_chunk", mark_first_chunk=False)
            return buffer, check_initial_payload(load_payload(buffer))

        model_buffer, payload = self._call("SendInitialModel (get initial model)", receive, self.rpc_timeout)
        data_size = model_buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_received += data_size

        # Notify the server that the initial model was received successfully
        self._notify("NotifyInitialModelReceived", self.stub.NotifyInitialModelReceived)

        return payload, payload['version'], data_size
