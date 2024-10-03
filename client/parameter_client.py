import time

from client.utils.config import GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS

import torch
from collections import defaultdict

import grpc
import grpc_observability
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io

from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

OTEL_EXPORT_INTERVAL_S = 0.5


class ParameterClient:
    def __init__(self, grpc_address, grpc_port, use_low_precision=False):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.stub = None
        self.channel = None
        self.total_data_sent = 0
        self.total_data_received = 0
        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32
        self.all_metrics = None
        self.otel_plugin = None

    def connect(self):
        self.all_metrics = defaultdict(list)

        otel_exporter = OTLPMetricExporter(insecure=True)
        reader = PeriodicExportingMetricReader(
            exporter=otel_exporter,
            export_interval_millis=OTEL_EXPORT_INTERVAL_S * 1000,
        )

        self.meter_provider = MeterProvider(metric_readers=[reader])
        metrics.set_meter_provider(self.meter_provider)
        self.meter = self.meter_provider.get_meter("parameter-client")

        self.data_sent_counter = self.meter.create_counter(
            "data_sent_bytes",
            description="Total bytes of data sent",
        )

        self.data_received_counter = self.meter.create_counter(
            "data_received_bytes",
            description="Total bytes of data received",
        )

        self.otel_plugin = grpc_observability.OpenTelemetryPlugin(
            meter_provider=self.meter_provider
        )
        self.otel_plugin.register_global()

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
        self.otel_plugin.deregister_global()
        # Sleep to make sure all metrics are exported.
        time.sleep(5)
        print("Metrics exported on client side:")
        for metric in self.all_metrics:
            print(metric)

    def send_gradients(self, grads, big_steps, model_version):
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
        self.data_sent_counter.add(data_size)
        
        return data_size

    def get_updated_parameters(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                    buffer.write(response.parameter_chunk)
                
                buffer.seek(0)
                data = torch.load(buffer)
                
                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Increment the data received metric
                self.data_received_counter.add(data_size)
                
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
                state_data = torch.load(buffer)
                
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
                init_model_data = torch.load(model_buffer)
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
