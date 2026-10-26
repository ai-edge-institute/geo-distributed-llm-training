import time
from typing import NamedTuple

from client.utils.config import MAX_RETRY_ATTEMPTS, PROTOCOL_VERSION
from shared.config import GRPC_CHUNK_SIZE
from shared.model_payload import check_initial_payload, load_payload

import torch

import grpc
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from shared.compression import PayloadCodec

JOIN_INITIAL = parameter_server_pb2.JOIN_INITIAL
JOIN_RESTORE = parameter_server_pb2.JOIN_RESTORE
UPLOAD_INITIAL = parameter_server_pb2.UPLOAD_INITIAL
DOWNLOAD_INITIAL = parameter_server_pb2.DOWNLOAD_INITIAL
DOWNLOAD_LATEST = parameter_server_pb2.DOWNLOAD_LATEST


class JoinResult(NamedTuple):
    action: int           # UPLOAD_INITIAL | DOWNLOAD_INITIAL | DOWNLOAD_LATEST
    session: str
    has_model: bool
    model_version: int
    ps_id: str


class ParameterClient:
    """gRPC client of the parameter server, protocol version 2: ``join()`` (``NegotiateInitialUpload``) sends the rank,
    the task type, the adaptation and the payload compression and gets the session that every later request carries
    (``ClientRequest``, or the first message of an upload stream). Payloads are ``torch.save`` dicts of tensors and
    plain values, loaded with ``weights_only=True``; the initial model is ``shared/model_payload.py``'s payload."""

    def __init__(self, grpc_address, grpc_port, use_low_precision=False,
                 payload_compression="off", quantization_mode="minmax_uint16", *, worker_rank=0):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.target = f"{grpc_address}:{grpc_port}"
        self.stub = None
        self.channel = None
        self.worker_rank = worker_rank
        self.session = ""   # handed out by join()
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

        self.total_data_sent = 0
        self.total_data_received = 0

    def connect(self):
        max_retries = 5
        retry_delay = 10

        for attempt in range(max_retries):
            try:
                self.channel = grpc.insecure_channel(f"{self.grpc_address}:{self.grpc_port}")
                # Optionally, you can check if the channel is ready
                grpc.channel_ready_future(self.channel).result(timeout=10)
                print("Channel established successfully.")
                break  # Exit the loop if successful
            except (grpc.RpcError, grpc.FutureTimeoutError) as e:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
        else:
            print("Failed to establish gRPC channel after several attempts.")

        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
    
    def close(self):
        self.channel.close()

    def _request(self):
        return parameter_server_pb2.ClientRequest(worker_rank=self.worker_rank, session=self.session)

    def _chunks(self, payload, message_type, field, **first_fields):
        """The request stream of an upload: chunks of ``GRPC_CHUNK_SIZE`` bytes, the identity on the first one."""
        return _stream_chunks(payload, message_type, field,
                              dict(worker_rank=self.worker_rank, session=self.session, **first_fields))

    def join(self, kind=JOIN_INITIAL, *, task_type, adaptation="", num_workers=0):
        """``NegotiateInitialUpload``: the PS checks the rank and the settings and hands out the session; returns a
        ``JoinResult`` (what to do next: upload or download the initial model, or download the latest one)."""
        request = parameter_server_pb2.NegotiationRequest(
            worker_rank=self.worker_rank, protocol_version=PROTOCOL_VERSION, join=kind, task_type=task_type,
            adaptation=adaptation or "", payload_compression=self.codec.mode,
            quantization_mode=self.codec.quantization_mode, use_low_precision=self.use_low_precision,
            num_workers=num_workers or 0)
        response = self._call_with_retry("join the parameter server", lambda: self.stub.NegotiateInitialUpload(request))
        if response.protocol_version != PROTOCOL_VERSION or not response.session:
            raise Exception(f"the parameter server at {self.target} speaks protocol version "
                            f"{response.protocol_version or 1}, this client version {PROTOCOL_VERSION}: run the "
                            f"clients and the parameter server from the same version of the code")
        self.session = response.session
        return JoinResult(response.action, response.session, response.has_model, response.model_version,
                          response.ps_id)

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
        self._call_with_retry(
            "send gradients",
            lambda: self.stub.ReceiveGradients(
                self._chunks(serialized_grads, parameter_server_pb2.GradientRequest, "gradient_chunk")),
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

    def get_updated_parameters(self):
        def receive():
            buffer = self._receive(self.stub.SendUpdatedParameters(self._request()), "parameter_chunk")
            data = self._load_parameters(buffer)

            data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
            self.total_data_received += data_size

            # Notify the server that parameters were received successfully
            self.stub.NotifyParametersReceived(self._request())

            updated_params, version = self._unpack_parameters(data)
            self.last_timing["recv_end"] = time.time()

            return updated_params, version, data_size
        return self._call_with_retry("get updated parameters", receive)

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

        self._call_with_retry(
            "send the RAVAN state",
            lambda: self.stub.ReceiveRavanState(
                self._chunks(serialized_state, parameter_server_pb2.RavanStateChunk, "payload")),
        )
        self.last_timing["send_end"] = time.time()

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_ravan_update(self):
        """Receive the aggregated RAVAN state (``SendRavanUpdate``); returns (state, version, size in MB)."""
        def receive():
            buffer = self._receive(self.stub.SendRavanUpdate(self._request()), "payload")
            data = load_payload(buffer)

            data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
            self.total_data_received += data_size

            # Notify the server that the update was received successfully
            self.stub.NotifyParametersReceived(self._request())
            self.last_timing["recv_end"] = time.time()

            return data['ravan_state'], data['version'], data_size
        return self._call_with_retry("get the RAVAN update", receive)

    def check_sync_status(self):
        return self._call_with_retry(
            "check sync status",
            lambda: self.stub.CheckSyncStatus(self._request()).should_sync,
        )

    def get_latest_model_state(self):
        def receive():
            buffer = self._receive(self.stub.GetLatestModelState(self._request()), "state_chunk", mark_first_chunk=False)
            state_data = load_payload(buffer)

            data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
            self.total_data_received += data_size

            # Notify the server that the model state was received successfully
            self.stub.NotifyModelStateReceived(self._request())

            return state_data['model_state'], state_data['version'], data_size
        return self._call_with_retry("get latest model state", receive)

    def send_initial_model(self, payload):
        """Upload the initial model: ``payload`` from ``shared.model_payload.initial_model_payload`` (a state dict,
        the parameter names, the tied tensors, the model arguments, the version), never a pickled module."""
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        serialized_model = buffer.getvalue()

        self._call_with_retry(
            "send initial model",
            lambda: self.stub.ReceiveInitialModel(
                self._chunks(serialized_model, parameter_server_pb2.ModelRequest, "model_chunk",
                             version=payload["version"])),
        )

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_initial_model(self):
        """Download the initial model: (payload, version, size in MB); the payload's ``state`` goes into the model
        the client built from its own configuration."""
        def receive():
            model_buffer = self._receive(self.stub.SendInitialModel(self._request()), "model_chunk",
                                         mark_first_chunk=False)
            payload = check_initial_payload(load_payload(model_buffer))
            model_version = payload['version']

            data_size = model_buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
            self.total_data_received += data_size

            # Notify the server that the initial model was received successfully
            self.stub.NotifyInitialModelReceived(self._request())

            return payload, model_version, data_size
        return self._call_with_retry("get initial model", receive)

    @staticmethod
    def _call_with_retry(what, call):
        """Run ``call()`` (one RPC exchange) up to ``MAX_RETRY_ATTEMPTS`` times (5 s apart) while it raises
        ``grpc.RpcError``; after the last attempt raise ``Exception("Failed to <what> after N attempts: ...")``.
        Returns what ``call()`` returns."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                return call()
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to {what} after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying


def _stream_chunks(payload, message_type, field, identity):
    """The request stream of an upload RPC: ``message_type(field=...)`` messages of ``GRPC_CHUNK_SIZE`` bytes; the first
    one also carries ``identity`` (the worker rank, the session, and the version of an initial model)."""
    for i in range(0, max(len(payload), 1), GRPC_CHUNK_SIZE):
        yield message_type(**{field: payload[i:i + GRPC_CHUNK_SIZE]}, **(identity if i == 0 else {}))
