import time
import torch
import grpc
import io
from typing import Dict, Tuple

import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc

from client.utils.config import GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS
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
        self.data_sent_counter = None
        self.data_received_counter = None
        self.tracer = None

    def connect(self):
        meter = metrics.get_meter(f"client.parameter_client.{self.global_rank}")
        self.tracer = trace.get_tracer("training_client")

        self.data_sent_counter = meter.create_counter(
            "data_sent_bytes", "MB", description="Total bytes of data sent"
        )
        self.data_received_counter = meter.create_counter(
            "data_received_bytes", "MB", description="Total bytes of data received"
        )

        max_retries = 5
        retry_delay = 10
        for attempt in range(max_retries):
            try:
                self.channel = grpc.insecure_channel(f"{self.grpc_address}:{self.grpc_port}")
                grpc.channel_ready_future(self.channel).result(timeout=10)
                print("Channel established successfully.")
                break
            except (grpc.RpcError, grpc.FutureTimeoutError) as e:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
        else:
            print("Failed to establish gRPC channel after several attempts.")

        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)

    def close(self):
        if self.channel:
            self.channel.close()

    def _serialize_and_send_chunked(self, data: Dict, request_type: str) -> float:
        """
        Helper method to serialize data and send it in chunks.
        Returns the size in MB.
        """
        buffer = io.BytesIO()
        with self.tracer.start_as_current_span(f"serialize_{request_type}_to_buffer"):
            # Convert tensors to appropriate precision
            if 'grads' in data:
                data['grads'] = [g.to(self.dtype) for g in data['grads']]
            elif 'ravan_state' in data:
                data['ravan_state'] = {k: v.to(self.dtype) for k, v in data['ravan_state'].items()}
            
            torch.save(data, buffer)
            serialized = buffer.getvalue()

        size_mb = buffer.getbuffer().nbytes / (1024*1024)
        self.total_data_sent += size_mb
        self.data_sent_counter.add(size_mb)
        
        return serialized, size_mb

    def _receive_and_deserialize_chunked(self, response_iterator, response_type: str) -> Tuple[Dict, float]:
        """
        Helper method to receive chunked data and deserialize it.
        Returns the deserialized data and size in MB.
        """
        buffer = io.BytesIO()
        with self.tracer.start_as_current_span(f"receive_{response_type}_bytes"):
            for resp in response_iterator:
                if hasattr(resp, 'parameter_chunk'):
                    buffer.write(resp.parameter_chunk)
                elif hasattr(resp, 'payload'):
                    buffer.write(resp.payload)
                elif hasattr(resp, 'state_chunk'):
                    buffer.write(resp.state_chunk)
                elif hasattr(resp, 'model_chunk'):
                    buffer.write(resp.model_chunk)

        buffer.seek(0)
        with self.tracer.start_as_current_span(f"deserialize_buffer_to_{response_type}"):
            data = torch.load(buffer)

        size_mb = buffer.getbuffer().nbytes / (1024*1024)
        self.total_data_received += size_mb
        self.data_received_counter.add(size_mb)
        
        return data, size_mb

    # ==================== Original LoRA Methods ====================
    
    def send_gradients(self, grads, big_steps, model_version):
        """Send gradients to parameter server (LoRA method)."""
        data = {
            'grads': grads,
            'big_steps': big_steps,
            'model_version': model_version
        }
        
        serialized, size_mb = self._serialize_and_send_chunked(data, "gradients")

        def gen():
            for i in range(0, len(serialized), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.GradientRequest(gradient_chunk=serialized[i:i+GRPC_CHUNK_SIZE])

        with self.tracer.start_as_current_span("send_model_bytes"):
            for attempt in range(MAX_RETRY_ATTEMPTS):
                try:
                    self.stub.ReceiveGradients(gen())
                    break
                except grpc.RpcError as e:
                    if attempt == MAX_RETRY_ATTEMPTS - 1:
                        raise
                    time.sleep(5)

        return size_mb

    def get_updated_parameters(self):
        """Get updated parameters from parameter server (LoRA method)."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                data, size_mb = self._receive_and_deserialize_chunked(
                    self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()),
                    "parameters"
                )
                
                self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())

                updated = {k: v.float() for k, v in data['model_state'].items()}
                return updated, data['version'], size_mb
            except grpc.RpcError:
                if attempt == MAX_RETRY_ATTEMPTS-1:
                    raise
                time.sleep(5)

    # ==================== RAVAN-Specific Methods ====================
    
    def send_ravan_state(self, ravan_state: Dict[str, torch.Tensor], big_steps: int, version: int) -> float:
        """
        Send RAVAN state (only trainable parameters) to parameter server.
        
        Args:
            ravan_state: Dictionary containing only trainable RAVAN parameters (R and scaling)
            big_steps: Number of training steps since last sync
            version: Current model version
            
        Returns:
            Size of data sent in MB
        """
        data = {
            'ravan_state': ravan_state,
            'big_steps': big_steps,
            'version': version
        }
        
        serialized, size_mb = self._serialize_and_send_chunked(data, "ravan_state")

        def gen():
            for i in range(0, len(serialized), GRPC_CHUNK_SIZE):
                chunk = serialized[i:i+GRPC_CHUNK_SIZE]
                yield parameter_server_pb2.RavanStateChunk(payload=chunk)

        with self.tracer.start_as_current_span("send_ravan_state"):
            for attempt in range(MAX_RETRY_ATTEMPTS):
                try:
                    self.stub.ReceiveRavanState(gen())
                    break
                except grpc.RpcError as e:
                    if attempt == MAX_RETRY_ATTEMPTS - 1:
                        raise
                    time.sleep(5)

        return size_mb

    def get_ravan_update(self) -> Tuple[Dict[str, torch.Tensor], int, float]:
        """
        Get updated RAVAN state from parameter server.
        
        Returns:
            Tuple of (ravan_state_dict, version, size_mb)
        """
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                data, size_mb = self._receive_and_deserialize_chunked(
                    self.stub.SendRavanUpdate(parameter_server_pb2.EmptyRequest()),
                    "ravan_update"
                )
                
                self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                
                return data['ravan_state'], data['version'], size_mb
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise
                time.sleep(5)

    # ==================== Common Methods ====================
    
    def check_sync_status(self):
        """Check if synchronization is needed."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                resp = self.stub.CheckSyncStatus(parameter_server_pb2.EmptyRequest())
                return resp.should_sync
            except grpc.RpcError:
                time.sleep(5)

    def get_latest_model_state(self):
        """Get the latest model state from parameter server."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                data, size_mb = self._receive_and_deserialize_chunked(
                    self.stub.GetLatestModelState(parameter_server_pb2.EmptyRequest()),
                    "latest_model"
                )
                
                self.stub.NotifyModelStateReceived(parameter_server_pb2.EmptyRequest())
                return data['model_state'], data['version'], size_mb
            except grpc.RpcError:
                time.sleep(5)

    def send_initial_model(self, model):
        """Send initial model to parameter server."""
        buffer = io.BytesIO()
        torch.save(model, buffer)
        serialized = buffer.getvalue()
        
        def gen():
            for i in range(0, len(serialized), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.ModelRequest(model_chunk=serialized[i:i+GRPC_CHUNK_SIZE])
        
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveInitialModel(gen())
                break
            except grpc.RpcError:
                time.sleep(5)
        
        size_mb = buffer.getbuffer().nbytes/(1024*1024)
        self.total_data_sent += size_mb
        self.data_sent_counter.add(size_mb)
        return size_mb

    def get_initial_model(self):
        """Get initial model from parameter server."""
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                data, size_mb = self._receive_and_deserialize_chunked(
                    self.stub.SendInitialModel(parameter_server_pb2.EmptyRequest()),
                    "initial_model"
                )
                
                self.stub.NotifyInitialModelReceived(parameter_server_pb2.EmptyRequest())
                return data['model'], data['version'], size_mb
            except grpc.RpcError:
                time.sleep(5)


# Backward compatibility: alias for existing code
ParameterClient = ParameterClient


# ==================== RAVAN Server-Side Aggregation Logic ====================

def aggregate_ravan_states(ravan_states: list) -> Dict[str, torch.Tensor]:
    """
    Aggregate RAVAN states from multiple clients.
    
    Args:
        ravan_states: List of RAVAN state dictionaries from different clients
        
    Returns:
        Aggregated RAVAN state dictionary
    """
    if not ravan_states:
        return {}
    
    # Initialize the aggregated state with the first client's state
    aggregated_state = {}
    
    # Get all parameter names from the first state
    param_names = list(ravan_states[0].keys())
    
    for param_name in param_names:
        # Stack tensors from all clients
        param_tensors = [state[param_name] for state in ravan_states if param_name in state]
        
        if param_tensors:
            # For RAVAN, we need special handling based on parameter type
            if 'ravan_R' in param_name:
                # For R matrices, we apply scaling-weighted averaging
                # Extract corresponding scaling factors
                scaling_param_name = param_name.replace('ravan_R', 'ravan_scaling')
                scaling_factors = [state.get(scaling_param_name, torch.tensor(1.0)) for state in ravan_states]
                
                # Weighted average of R matrices
                weighted_sum = torch.zeros_like(param_tensors[0])
                total_weight = 0.0
                
                for r_tensor, scaling in zip(param_tensors, scaling_factors):
                    weight = scaling.item() if scaling.numel() == 1 else scaling
                    weighted_sum += weight * r_tensor
                    total_weight += weight
                
                if total_weight > 0:
                    aggregated_state[param_name] = weighted_sum / total_weight
                else:
                    aggregated_state[param_name] = torch.stack(param_tensors).mean(dim=0)
                    
            elif 'ravan_scaling' in param_name:
                # For scaling factors, we take the mean
                aggregated_state[param_name] = torch.stack(param_tensors).mean(dim=0)
                
            else:
                # For other parameters (A, B if they were trainable), simple averaging
                aggregated_state[param_name] = torch.stack(param_tensors).mean(dim=0)
    
    return aggregated_state


def create_ravan_compatible_parameter_server():
    """
    Example of how the parameter server should be modified to handle RAVAN.
    This is pseudocode showing the key changes needed.
    """
    # Pseudocode for parameter server modifications:
    
    class RavanCompatibleParameterServer:
        def __init__(self):
            self.ravan_states = []  # Store RAVAN states from clients
            self.current_version = 0
            
        def receive_ravan_state(self, request_iterator):
            """Handle incoming RAVAN state from client."""
            # Deserialize chunked RAVAN state
            buffer = io.BytesIO()
            for chunk in request_iterator:
                buffer.write(chunk.payload)
            
            buffer.seek(0)
            data = torch.load(buffer)
            
            # Store the RAVAN state
            self.ravan_states.append(data['ravan_state'])
            
            # If we have states from all expected clients, aggregate
            if len(self.ravan_states) >= self.expected_clients:
                self.aggregate_and_update_ravan()
            
            return parameter_server_pb2.Empty()
        
        def aggregate_and_update_ravan(self):
            """Aggregate RAVAN states and prepare for distribution."""
            aggregated_state = aggregate_ravan_states(self.ravan_states)
            
            # Update global RAVAN state
            self.global_ravan_state = aggregated_state
            self.current_version += 1
            
            # Clear accumulated states
            self.ravan_states = []
        
        def send_ravan_update(self, request):
            """Send aggregated RAVAN state back to client."""
            data = {
                'ravan_state': self.global_ravan_state,
                'version': self.current_version
            }
            
            # Serialize and send in chunks
            buffer = io.BytesIO()
            torch.save(data, buffer)
            payload = buffer.getvalue()
            
            for i in range(0, len(payload), GRPC_CHUNK_SIZE):
                chunk = payload[i:i+GRPC_CHUNK_SIZE]
                yield parameter_server_pb2.RavanUpdateResponse(payload=chunk)


# ==================== Testing and Validation ====================

def test_ravan_parameter_client():
    """Test function for RAVAN parameter client functionality."""
    print("Testing RAVAN Parameter Client...")
    
    # Create dummy RAVAN state
    dummy_ravan_state = {
        'model.attn.c_attn.ravan_R.head_0': torch.randn(8, 8),
        'model.attn.c_attn.ravan_scaling.head_0': torch.tensor(1.0),
        'model.attn.c_attn.ravan_R.head_1': torch.randn(8, 8),
        'model.attn.c_attn.ravan_scaling.head_1': torch.tensor(0.8),
    }
    
    print(f"Dummy RAVAN state keys: {list(dummy_ravan_state.keys())}")
    print(f"Total parameters: {sum(p.numel() for p in dummy_ravan_state.values())}")
    
    # Test aggregation
    ravan_states = [dummy_ravan_state, dummy_ravan_state]  # Simulate 2 clients
    aggregated = aggregate_ravan_states(ravan_states)
    
    print(f"Aggregated state keys: {list(aggregated.keys())}")
    print("✅ RAVAN parameter client test completed!")
    
    return aggregated


if __name__ == "__main__":
    test_ravan_parameter_client()