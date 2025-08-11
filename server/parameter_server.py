"""
Complete Parameter Server with RAVAN Support
This module provides a full-featured parameter server that handles both LoRA and RAVAN training.
"""

import io
import torch
import grpc
import logging
import threading
import time
import argparse
from concurrent import futures
from typing import Dict, List, Optional

import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc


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
    
    # Filter out empty states
    valid_states = [state for state in ravan_states if state]
    if not valid_states:
        return {}
    
    # Initialize the aggregated state
    aggregated_state = {}
    
    # Get all parameter names from all states
    all_param_names = set()
    for state in valid_states:
        all_param_names.update(state.keys())
    
    for param_name in all_param_names:
        # Collect tensors for this parameter from all clients that have it
        param_tensors = []
        scaling_factors = []
        
        for state in valid_states:
            if param_name in state:
                tensor = state[param_name]
                if tensor is not None and isinstance(tensor, torch.Tensor):
                    param_tensors.append(tensor)
                    
                    # If this is an R matrix, try to get the corresponding scaling factor
                    if 'ravan_R' in param_name:
                        scaling_param_name = param_name.replace('ravan_R', 'ravan_scaling')
                        scaling = state.get(scaling_param_name, torch.tensor(1.0))
                        if isinstance(scaling, torch.Tensor):
                            scaling_factors.append(scaling.item() if scaling.numel() == 1 else scaling)
                        else:
                            scaling_factors.append(1.0)
        
        if not param_tensors:
            continue
            
        # Improved aggregation logic for RAVAN
        if 'ravan_R' in param_name and len(scaling_factors) == len(param_tensors):
            # For R matrices, apply scaling-weighted averaging
            weighted_sum = torch.zeros_like(param_tensors[0])
            total_weight = 0.0
            
            for r_tensor, scaling in zip(param_tensors, scaling_factors):
                weight = scaling if isinstance(scaling, (int, float)) else scaling.item()
                weighted_sum += weight * r_tensor
                total_weight += abs(weight)  # Use absolute value to handle negative weights
            
            if total_weight > 1e-8:  # Avoid division by very small numbers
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


class RavanParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    """
    Enhanced Parameter Server that supports both LoRA and RAVAN training methods.
    """
    
    def __init__(self, rpc_num_workers: int, sync_interval: int, logger: logging.Logger):
        self.rpc_num_workers = rpc_num_workers
        self.sync_interval = sync_interval
        self.logger = logger
        
        # State management
        self.model_version = 0
        self.global_model_state = None
        self.initial_model = None
        
        # LoRA-specific state
        self.accumulated_gradients = []
        self.gradient_versions = []
        
        # RAVAN-specific state
        self.accumulated_ravan_states = []
        self.ravan_versions = []
        self.global_ravan_state = None
        
        # Synchronization
        self.lock = threading.Lock()
        self.should_sync = False
        self.last_sync_time = time.time()
        
        # Statistics
        self.total_data_received = 0
        self.total_data_sent = 0
        
        # Start the sync timer
        self._start_sync_timer()
    
    def _start_sync_timer(self):
        """Start the timer that triggers periodic synchronization."""
        def sync_timer():
            while True:
                time.sleep(self.sync_interval)
                with self.lock:
                    if len(self.accumulated_gradients) >= self.rpc_num_workers or \
                       len(self.accumulated_ravan_states) >= self.rpc_num_workers:
                        self.should_sync = True
                        self.logger.info("Sync timer triggered - setting should_sync=True")
        
        timer_thread = threading.Thread(target=sync_timer, daemon=True)
        timer_thread.start()
    
    def _deserialize_chunked_data(self, request_iterator):
        """Helper method to deserialize chunked data."""
        buffer = io.BytesIO()
        for chunk in request_iterator:
            if hasattr(chunk, 'gradient_chunk'):
                buffer.write(chunk.gradient_chunk)
            elif hasattr(chunk, 'payload'):
                buffer.write(chunk.payload)
            elif hasattr(chunk, 'model_chunk'):
                buffer.write(chunk.model_chunk)
        
        buffer.seek(0)
        data = torch.load(buffer, map_location='cpu')
        size_mb = buffer.getbuffer().nbytes / (1024 * 1024)
        return data, size_mb
    
    def _serialize_and_chunk_data(self, data, chunk_size=1024*1024):
        """Helper method to serialize and chunk data."""
        buffer = io.BytesIO()
        torch.save(data, buffer)
        payload = buffer.getvalue()
        
        for i in range(0, len(payload), chunk_size):
            yield payload[i:i+chunk_size]
    
    # ==================== Original LoRA Methods ====================
    
    def ReceiveGradients(self, request_iterator, context):
        """Receive gradients from clients (LoRA method)."""
        try:
            data, size_mb = self._deserialize_chunked_data(request_iterator)
            
            with self.lock:
                self.accumulated_gradients.append(data['grads'])
                self.gradient_versions.append(data['model_version'])
                self.total_data_received += size_mb
                
                self.logger.info(
                    f"Received gradients ({size_mb:.2f}MB) - "
                    f"Total accumulated: {len(self.accumulated_gradients)}/{self.rpc_num_workers}"
                )
                
                # Trigger aggregation if we have enough gradients
                if len(self.accumulated_gradients) >= self.rpc_num_workers:
                    self._aggregate_gradients()
            
            return parameter_server_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving gradients: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.Empty()
    
    def SendUpdatedParameters(self, request, context):
        """Send updated parameters to clients (LoRA method)."""
        try:
            with self.lock:
                if self.global_model_state is None:
                    context.set_code(grpc.StatusCode.UNAVAILABLE)
                    context.set_details("No updated parameters available")
                    return
                
                data = {
                    'model_state': self.global_model_state,
                    'version': self.model_version
                }
            
            for chunk in self._serialize_and_chunk_data(data):
                yield parameter_server_pb2.ParameterResponse(parameter_chunk=chunk)
                
        except Exception as e:
            self.logger.error(f"Error sending parameters: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
    
    def _aggregate_gradients(self):
        """Aggregate gradients from all clients (LoRA method)."""
        if not self.accumulated_gradients:
            return
        
        self.logger.info("Aggregating LoRA gradients...")
        
        # Simple gradient averaging
        num_gradients = len(self.accumulated_gradients[0])
        aggregated_grads = []
        
        for i in range(num_gradients):
            grad_list = [grads[i] for grads in self.accumulated_gradients if grads[i] is not None]
            if grad_list:
                avg_grad = torch.stack(grad_list).mean(dim=0)
                aggregated_grads.append(avg_grad)
            else:
                aggregated_grads.append(None)
        
        # Apply gradients to global model state (simple SGD update)
        if self.global_model_state is not None:
            param_names = list(self.global_model_state.keys())
            lr = 0.01  # Simple learning rate
            
            for i, grad in enumerate(aggregated_grads):
                if grad is not None and i < len(param_names):
                    param_name = param_names[i]
                    if param_name in self.global_model_state:
                        self.global_model_state[param_name] -= lr * grad
        
        # Clear accumulated gradients
        self.accumulated_gradients.clear()
        self.gradient_versions.clear()
        self.model_version += 1
        
        self.logger.info(f"LoRA gradient aggregation complete - new version: {self.model_version}")
    
    # ==================== RAVAN-Specific Methods ====================
    
    def ReceiveRavanState(self, request_iterator, context):
        """Receive RAVAN state from clients."""
        try:
            data, size_mb = self._deserialize_chunked_data(request_iterator)
            
            with self.lock:
                self.accumulated_ravan_states.append(data['ravan_state'])
                self.ravan_versions.append(data['version'])
                self.total_data_received += size_mb
                
                self.logger.info(
                    f"Received RAVAN state ({size_mb:.2f}MB) with {len(data['ravan_state'])} parameters - "
                    f"Total accumulated: {len(self.accumulated_ravan_states)}/{self.rpc_num_workers}"
                )
                
                # Debug: Print received parameter names
                param_names = list(data['ravan_state'].keys())
                self.logger.debug(f"Received RAVAN parameters: {param_names[:5]}...")  # Log first 5
                
                # Trigger aggregation if we have enough states
                if len(self.accumulated_ravan_states) >= self.rpc_num_workers:
                    self._aggregate_ravan_states()
            
            return parameter_server_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving RAVAN state: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.Empty()
    
    def SendRavanUpdate(self, request, context):
        """Send aggregated RAVAN state to clients."""
        try:
            with self.lock:
                if self.global_ravan_state is None:
                    context.set_code(grpc.StatusCode.UNAVAILABLE)
                    context.set_details("No RAVAN update available")
                    return
                
                data = {
                    'ravan_state': self.global_ravan_state,
                    'version': self.model_version
                }
                
                self.logger.info(
                    f"Sending RAVAN update with {len(self.global_ravan_state)} parameters, "
                    f"version: {self.model_version}"
                )
            
            for chunk in self._serialize_and_chunk_data(data):
                yield parameter_server_pb2.RavanUpdateResponse(payload=chunk)
                
        except Exception as e:
            self.logger.error(f"Error sending RAVAN update: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
    
    def _aggregate_ravan_states(self):
        """Aggregate RAVAN states from all clients."""
        if not self.accumulated_ravan_states:
            return
        
        self.logger.info(f"Aggregating RAVAN states from {len(self.accumulated_ravan_states)} clients...")
        
        # Debug: Print all parameter names from all clients
        for i, state in enumerate(self.accumulated_ravan_states):
            self.logger.debug(f"Client {i} RAVAN parameters: {len(state)} params")
        
        # Use the aggregation function
        self.global_ravan_state = aggregate_ravan_states(self.accumulated_ravan_states)
        
        if self.global_ravan_state:
            self.logger.info(
                f"RAVAN aggregation complete - "
                f"Aggregated {len(self.global_ravan_state)} parameters"
            )
            self.logger.debug(f"Aggregated parameters: {list(self.global_ravan_state.keys())[:5]}...")
        else:
            self.logger.warning("RAVAN aggregation resulted in empty state")
        
        # Clear accumulated states
        self.accumulated_ravan_states.clear()
        self.ravan_versions.clear()
        self.model_version += 1
        
        self.logger.info(f"RAVAN aggregation complete - new version: {self.model_version}")
    
    # ==================== Common Methods ====================
    
    def CheckSyncStatus(self, request, context):
        """Check if synchronization should be triggered."""
        with self.lock:
            current_time = time.time()
            time_since_last_sync = current_time - self.last_sync_time
            
            # Trigger sync based on time or accumulation
            should_sync = (
                self.should_sync or 
                time_since_last_sync >= self.sync_interval or
                len(self.accumulated_gradients) >= self.rpc_num_workers or
                len(self.accumulated_ravan_states) >= self.rpc_num_workers
            )
            
            if should_sync:
                self.should_sync = False
                self.last_sync_time = current_time
                self.logger.info("Sync status check: triggering sync")
            
            return parameter_server_pb2.SyncStatusResponse(should_sync=should_sync)
    
    def ReceiveInitialModel(self, request_iterator, context):
        """Receive initial model from the first client."""
        try:
            data, size_mb = self._deserialize_chunked_data(request_iterator)
            
            with self.lock:
                self.initial_model = data
                # Initialize global model state from the initial model
                if hasattr(data, 'state_dict'):
                    self.global_model_state = {k: v.clone() for k, v in data.state_dict().items()}
                else:
                    # If data is already a state dict
                    self.global_model_state = {k: v.clone() for k, v in data.items()}
                self.total_data_received += size_mb
                
                self.logger.info(
                    f"Received initial model ({size_mb:.2f}MB) with "
                    f"{len(self.global_model_state)} parameters"
                )
            
            return parameter_server_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving initial model: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.Empty()
    
    def SendInitialModel(self, request, context):
        """Send initial model to clients."""
        try:
            with self.lock:
                if self.initial_model is None:
                    context.set_code(grpc.StatusCode.UNAVAILABLE)
                    context.set_details("No initial model available")
                    return
                
                data = {
                    'model': self.initial_model,
                    'version': self.model_version
                }
            
            for chunk in self._serialize_and_chunk_data(data):
                yield parameter_server_pb2.ModelResponse(model_chunk=chunk)
                
        except Exception as e:
            self.logger.error(f"Error sending initial model: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
    
    def GetLatestModelState(self, request, context):
        """Get the latest model state."""
        try:
            with self.lock:
                if self.global_model_state is None:
                    context.set_code(grpc.StatusCode.UNAVAILABLE)
                    context.set_details("No model state available")
                    return
                
                data = {
                    'model_state': self.global_model_state,
                    'version': self.model_version
                }
            
            for chunk in self._serialize_and_chunk_data(data):
                yield parameter_server_pb2.ModelStateResponse(state_chunk=chunk)
                
        except Exception as e:
            self.logger.error(f"Error sending model state: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
    
    def NotifyParametersReceived(self, request, context):
        """Acknowledge that parameters were received by client."""
        return parameter_server_pb2.Empty()
    
    def NotifyInitialModelReceived(self, request, context):
        """Acknowledge that initial model was received by client."""
        return parameter_server_pb2.Empty()
    
    def NotifyModelStateReceived(self, request, context):
        """Acknowledge that model state was received by client."""
        return parameter_server_pb2.Empty()
    
    def get_statistics(self):
        """Get server statistics."""
        with self.lock:
            return {
                'model_version': self.model_version,
                'accumulated_gradients': len(self.accumulated_gradients),
                'accumulated_ravan_states': len(self.accumulated_ravan_states),
                'total_data_received': self.total_data_received,
                'total_data_sent': self.total_data_sent,
                'has_global_model': self.global_model_state is not None,
                'has_global_ravan_state': self.global_ravan_state is not None,
            }


def serve_ravan_parameter_server(
    rpc_master_port: int,
    rpc_num_workers: int,
    sync_interval: int,
    log_folder: str = "logs"
):
    """
    Start the RAVAN-enabled parameter server.
    """
    # Set up logging
    import os
    os.makedirs(log_folder, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_folder, 'parameter_server.log')),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # Create server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    parameter_server = RavanParameterServer(rpc_num_workers, sync_interval, logger)
    
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        parameter_server, server
    )
    
    listen_addr = f'[::]:{rpc_master_port}'
    server.add_insecure_port(listen_addr)
    
    logger.info(f"Starting RAVAN Parameter Server on {listen_addr}")
    logger.info(f"Configuration: workers={rpc_num_workers}, sync_interval={sync_interval}s")
    
    server.start()
    
    try:
        while True:
            time.sleep(60)  # Print stats every minute
            stats = parameter_server.get_statistics()
            logger.info(f"Server stats: {stats}")
            
    except KeyboardInterrupt:
        logger.info("Shutting down parameter server...")
        server.stop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAVAN-enabled Parameter Server")
    parser.add_argument("--rpc_master_port", type=int, default=4242, 
                       help="Port for the parameter server")
    parser.add_argument("--rpc_num_workers", type=int, default=1,
                       help="Number of worker clients")
    parser.add_argument("--sync_interval", type=int, default=20,
                       help="Synchronization interval in seconds")
    parser.add_argument("--log_folder", type=str, default="logs",
                       help="Folder for log files")
    
    args = parser.parse_args()
    
    serve_ravan_parameter_server(
        args.rpc_master_port,
        args.rpc_num_workers, 
        args.sync_interval,
        args.log_folder
    )