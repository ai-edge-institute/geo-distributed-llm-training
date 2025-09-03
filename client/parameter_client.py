import time

from client.utils.config import GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS

import torch

import grpc
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from opentelemetry import metrics, trace

class ParameterClient:
    def __init__(self, grpc_address, grpc_port, global_rank, use_low_precision=False):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.global_rank = global_rank
        self.stub = None
        self.channel = None
        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32

        self.total_data_sent = 0
        self.total_data_received = 0
        self.telemetry_data_sent_counter = None
        self.telemetry_data_received_counter = None
        self.tracer = None

    def connect(self, disable_opentele=False):
        if not disable_opentele:
            meter = metrics.get_meter(f"client.parameter_client.{self.global_rank}")
            self.tracer = trace.get_tracer("training_client")

            self.telemetry_data_sent_counter = meter.create_counter(
                "data_sent_bytes",
                "MB",
                description="Total bytes of data sent",
            )

            self.telemetry_data_received_counter = meter.create_counter(
                "data_received_bytes",
                "MB",
                description="Total bytes of data received",
            )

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

    def send_gradients(self, grads, big_steps, model_version):
        if self.tracer:
            with self.tracer.start_as_current_span("serialize_local_model_to_buffer"):
                buffer = io.BytesIO()
                torch.save({
                    'grads': [g.to(self.dtype) for g in grads],
                    'big_steps': big_steps,
                    'model_version': model_version
                }, buffer)
                serialized_grads = buffer.getvalue()
        else:
            buffer = io.BytesIO()
            torch.save({
                'grads': [g.to(self.dtype) for g in grads],
                'big_steps': big_steps,
                'model_version': model_version
            }, buffer)
            serialized_grads = buffer.getvalue()
        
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
        
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size

        # Increment the data sent metric
        if self.telemetry_data_sent_counter:
            self.telemetry_data_sent_counter.add(data_size)
        
        return data_size

    def get_updated_parameters(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                if self.tracer:
                    with self.tracer.start_as_current_span("receive_model_bytes"):
                        buffer = io.BytesIO()
                        for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                            buffer.write(response.parameter_chunk)
                    
                    with self.tracer.start_as_current_span("deserialize_buffer_to_local_model"):
                        buffer.seek(0)
                        data = torch.load(buffer, weights_only=False)
                    
                        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                        self.total_data_received += data_size

                        # Increment the data received metric
                        if self.telemetry_data_received_counter:
                            self.telemetry_data_received_counter.add(data_size)
                        
                        # Notify the server that parameters were received successfully
                        self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                        
                        # Convert parameters back to float32
                        updated_params = {k: v.float() for k, v in data['model_state'].items()}
                        
                        return updated_params, data['version'], data_size
                else:
                    buffer = io.BytesIO()
                    for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                        buffer.write(response.parameter_chunk)
                    
                    buffer.seek(0)
                    data = torch.load(buffer, weights_only=False)
                    
                    data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                    self.total_data_received += data_size
                    
                    # Notify the server that parameters were received successfully
                    self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                    
                    # Convert parameters back to float32
                    updated_params = {k: v.float() for k, v in data['model_state'].items()}
                    
                    return updated_params, data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get updated parameters after {MAX_RETRY_ATTEMPTS} attempts: {e}")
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

                # Increment the data received metric
                if self.telemetry_data_received_counter:
                    self.telemetry_data_received_counter.add(data_size)
                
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

        # Increment the data received metric
        if self.telemetry_data_sent_counter:
            self.telemetry_data_sent_counter.add(data_size)
        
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

                # Increment the data received metric
                if self.telemetry_data_received_counter:
                    self.telemetry_data_received_counter.add(data_size)
                
                # Notify the server that the initial model was received successfully
                self.stub.NotifyInitialModelReceived(parameter_server_pb2.EmptyRequest())
                
                return model, model_version, data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying
