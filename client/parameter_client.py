import time

from client.utils.config import GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS

import torch

import grpc
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from shared.compression import PayloadCodec

class ParameterClient:
    def __init__(self, grpc_address, grpc_port, global_rank, use_low_precision=False,
                 payload_compression="off", quantization_mode="minmax_uint16"):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.global_rank = global_rank
        self.stub = None
        self.channel = None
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
        self.tracer = None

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
        if self.tracer:
            with self.tracer.start_as_current_span("serialize_local_model_to_buffer"):
                buffer, serialized_grads = self._serialize_gradients(grads, big_steps, model_version, names)
        else:
            buffer, serialized_grads = self._serialize_gradients(grads, big_steps, model_version, names)
        
        def grad_generator():
            for i in range(0, len(serialized_grads), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.GradientRequest(gradient_chunk=serialized_grads[i:i+GRPC_CHUNK_SIZE])

        if self.tracer:
            with self.tracer.start_as_current_span("send_model_bytes"):
                for attempt in range(MAX_RETRY_ATTEMPTS):
                    try:
                        self.stub.ReceiveGradients(grad_generator())
                        break
                    except grpc.RpcError as e:
                        if attempt == MAX_RETRY_ATTEMPTS - 1:
                            raise Exception(f"Failed to send gradients after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                        print(f"Attempt {attempt + 1} failed. Retrying...")
                        time.sleep(5)  # Wait for 5 second before retrying
        else:
            for attempt in range(MAX_RETRY_ATTEMPTS):
                try:
                    self.stub.ReceiveGradients(grad_generator())
                    break
                except grpc.RpcError as e:
                    if attempt == MAX_RETRY_ATTEMPTS - 1:
                        raise Exception(f"Failed to send gradients after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                    print(f"Attempt {attempt + 1} failed. Retrying...")
                    time.sleep(5)  # Wait for 5 second before retrying
        self.last_timing["send_end"] = time.time()
        
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def _load_parameters(self, buffer):
        """Parse a SendUpdatedParameters payload (buffer seeked to 0); _unpack_parameters finishes it."""
        if self.codec.enabled:
            return buffer   # decoded in _unpack_parameters, after the notification (as on CommOpt-multi-ps)
        return torch.load(buffer, weights_only=False)

    def _unpack_parameters(self, data):
        """(updated_params, version) from what _load_parameters returned."""
        if self.codec.enabled:
            updated_params, version, self.last_receive_stats = self.codec.decode_state(data, self.dtype)
            return updated_params, version
        # Convert parameters back to float32
        updated_params = {k: v.float() for k, v in data['model_state'].items()}
        return updated_params, data['version']

    def get_updated_parameters(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                if self.tracer:
                    with self.tracer.start_as_current_span("receive_model_bytes"):
                        buffer = io.BytesIO()
                        for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                            self.last_timing.setdefault("first_chunk", time.time())
                            buffer.write(response.parameter_chunk)
                    
                    with self.tracer.start_as_current_span("deserialize_buffer_to_local_model"):
                        buffer.seek(0)
                        data = self._load_parameters(buffer)
                    
                        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                        self.total_data_received += data_size

                        # Notify the server that parameters were received successfully
                        self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                        
                        updated_params, version = self._unpack_parameters(data)
                        self.last_timing["recv_end"] = time.time()
                        
                        return updated_params, version, data_size
                else:
                    buffer = io.BytesIO()
                    for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                        self.last_timing.setdefault("first_chunk", time.time())
                        buffer.write(response.parameter_chunk)
                    
                    buffer.seek(0)
                    data = self._load_parameters(buffer)
                    
                    data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                    self.total_data_received += data_size
                    
                    # Notify the server that parameters were received successfully
                    self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                    
                    updated_params, version = self._unpack_parameters(data)
                    self.last_timing["recv_end"] = time.time()
                    
                    return updated_params, version, data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get updated parameters after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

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

        def state_generator():
            for i in range(0, len(serialized_state), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.RavanStateChunk(payload=serialized_state[i:i+GRPC_CHUNK_SIZE])

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveRavanState(state_generator())
                break
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to send the RAVAN state after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying
        self.last_timing["send_end"] = time.time()

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_ravan_update(self):
        """Receive the aggregated RAVAN state (``SendRavanUpdate``); returns (state, version, size in MB)."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.SendRavanUpdate(parameter_server_pb2.EmptyRequest()):
                    self.last_timing.setdefault("first_chunk", time.time())
                    buffer.write(response.payload)

                buffer.seek(0)
                data = torch.load(buffer, weights_only=False)

                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Notify the server that the update was received successfully
                self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                self.last_timing["recv_end"] = time.time()

                return data['ravan_state'], data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get the RAVAN update after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def check_sync_status(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                response = self.stub.CheckSyncStatus(parameter_server_pb2.EmptyRequest())
                return response.should_sync
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to check sync status after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def get_latest_model_state(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.GetLatestModelState(parameter_server_pb2.EmptyRequest()):
                    buffer.write(response.state_chunk)
                
                buffer.seek(0)
                state_data = torch.load(buffer, weights_only=False)
                
                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Notify the server that the model state was received successfully
                self.stub.NotifyModelStateReceived(parameter_server_pb2.EmptyRequest())
                
                return state_data['model_state'], state_data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get latest model state after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def negotiate_initial_upload(self, worker_rank: int) -> bool:
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                response = self.stub.NegotiateInitialUpload(
                    parameter_server_pb2.NegotiationRequest(worker_rank=worker_rank)
                )
                return response.allowed
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to negotiate initial upload after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)

    def send_initial_model(self, model):
        buffer = io.BytesIO()
        torch.save(model, buffer)
        serialized_model = buffer.getvalue()

        def model_generator():
            for i in range(0, len(serialized_model), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.ModelRequest(model_chunk=serialized_model[i:i+GRPC_CHUNK_SIZE])

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveInitialModel(model_generator())
                break
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to send initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Error: {e}, Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        return data_size

    def get_initial_model(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                model_buffer = io.BytesIO()
                for response in self.stub.SendInitialModel(parameter_server_pb2.EmptyRequest()):
                    model_buffer.write(response.model_chunk)
                
                model_buffer.seek(0)
                init_model_data = torch.load(model_buffer, weights_only=False)
                model = init_model_data['model']
                model_version = init_model_data['version']
                
                data_size = model_buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Notify the server that the initial model was received successfully
                self.stub.NotifyInitialModelReceived(parameter_server_pb2.EmptyRequest())
                
                return model, model_version, data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying
