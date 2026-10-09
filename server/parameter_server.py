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
from google.protobuf import empty_pb2


def aggregate_ravan_states(ravan_states: list) -> Dict[str, torch.Tensor]:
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


class RavanParameterServer(parameter_server_pb2_grpc.ParameterServerServicer):
    
    def __init__(self, rpc_num_workers: int, sync_interval: int, logger: logging.Logger,
                 sync_mode: str = "async", sync_wait_timeout: float = 600.0):
        self.rpc_num_workers = rpc_num_workers
        self.sync_interval = sync_interval
        self.logger = logger
        # 'async': clients poll CheckSyncStatus (time-based, unchanged behaviour).
        # 'sync': clients sync every N big steps (client --sync_mode sync); the PS
        # then answers SendUpdatedParameters/SendRavanUpdate only after the round
        # that the asking client contributed to has been aggregated.
        self.sync_mode = sync_mode
        self.sync_wait_timeout = sync_wait_timeout
        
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
        self.round_condition = threading.Condition(self.lock)
        self.should_sync = False
        self.last_sync_time = time.time()
        
        # Statistics
        self.total_data_received = 0
        self.total_data_sent = 0
        
        # Start the sync timer
        self._start_sync_timer()
    
    def _start_sync_timer(self):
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
                # one {parameter name: pseudo-gradient} dict per worker
                if 'names' in data:
                    self.accumulated_gradients.append(dict(zip(data['names'], data['grads'])))
                else:
                    raise ValueError(
                        "gradient payload without 'names': this PS needs the client to send "
                        "the parameter name of every pseudo-gradient"
                    )
                self.gradient_versions.append(data['model_version'])
                self.total_data_received += size_mb
                
                self.logger.info(
                    f"Received gradients ({size_mb:.2f}MB) - "
                    f"Total accumulated: {len(self.accumulated_gradients)}/{self.rpc_num_workers}"
                )
                
                if len(self.accumulated_gradients) >= self.rpc_num_workers:
                    self._aggregate_gradients()
            
            return empty_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving gradients: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return empty_pb2.Empty()
    
    def SendUpdatedParameters(self, request, context):
        try:
            with self.lock:
                if self.sync_mode == "sync":
                    self._wait_for_round(lambda: len(self.accumulated_gradients) == 0, "parameters")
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
        if not self.accumulated_gradients:
            return
        
        self.logger.info("Aggregating LoRA gradients...")
        
        # Average the pseudo-gradients (global - local) of every parameter over the
        # workers that sent it and apply them with SGD, lr 1.0, as the pretraining PS
        # does: the new global value is the mean of the workers' local values.
        names = []
        for grads in self.accumulated_gradients:
            names.extend(n for n in grads if n not in names)

        applied = 0
        missing = []
        for name in names:
            grad_list = [grads[name].float() for grads in self.accumulated_gradients if grads.get(name) is not None]
            if not grad_list:
                continue
            avg_grad = torch.stack(grad_list).mean(dim=0)
            if self.global_model_state is not None and name in self.global_model_state:
                target = self.global_model_state[name]
                target -= avg_grad.to(target.dtype)
                applied += 1
            else:
                missing.append(name)
        self.logger.info(
            f"Applied averaged pseudo-gradients to {applied} parameters "
            f"from {len(self.accumulated_gradients)} workers"
        )
        if missing:
            self.logger.warning(f"{len(missing)} parameters not in the global state, ignored: {missing[:5]}")
        
        self.accumulated_gradients.clear()
        self.gradient_versions.clear()
        self.model_version += 1
        
        self.logger.info(f"LoRA gradient aggregation complete - new version: {self.model_version}")
        self.round_condition.notify_all()
        
    def ReceiveRavanState(self, request_iterator, context):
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
            
            return empty_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving RAVAN state: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return empty_pb2.Empty()
    
    def SendRavanUpdate(self, request, context):
        """Send aggregated RAVAN state to clients."""
        try:
            with self.lock:
                if self.sync_mode == "sync":
                    self._wait_for_round(
                        lambda: len(self.accumulated_ravan_states) == 0 and self.global_ravan_state is not None,
                        "RAVAN update",
                    )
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
        self.round_condition.notify_all()
        
    def _wait_for_round(self, predicate, what):
        """Sync mode only; called with self.lock held. Block until the pending round is aggregated."""
        if not self.round_condition.wait_for(predicate, timeout=self.sync_wait_timeout):
            self.logger.warning(
                f"Sync mode: waited {self.sync_wait_timeout:.0f}s for the round to complete; "
                f"sending the current {what} (version {self.model_version})"
            )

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
            
            return empty_pb2.Empty()
            
        except Exception as e:
            self.logger.error(f"Error receiving initial model: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return empty_pb2.Empty()
    
    def SendInitialModel(self, request, context):
        """Send initial moel to clients."""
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
        return empty_pb2.Empty()
    
    def NotifyInitialModelReceived(self, request, context):
        """Acknowledge that initial model was received by client."""
        return empty_pb2.Empty()
    
    def NotifyModelStateReceived(self, request, context):
        """Acknowledge that model state was received by client."""
        return empty_pb2.Empty()

    def NegotiateInitialUpload(self, request, context):
        """Decide whether a worker may upload the initial model (RPC as on main).

        Worker 0 is the one that uploads the initial model (the client does so
        unconditionally today, see client/train.py), so only worker 0 is allowed.
        """
        allowed = (request.worker_rank == 0)
        return parameter_server_pb2.NegotiationResponse(allowed=allowed)
    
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
    log_folder: str = "logs",
    sync_mode: str = "async",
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
    parameter_server = RavanParameterServer(rpc_num_workers, sync_interval, logger, sync_mode=sync_mode)
    
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        parameter_server, server
    )
    
    listen_addr = f'[::]:{rpc_master_port}'
    server.add_insecure_port(listen_addr)
    
    logger.info(f"Starting RAVAN Parameter Server on {listen_addr}")
    logger.info(f"Configuration: workers={rpc_num_workers}, sync_interval={sync_interval}s, sync_mode={sync_mode}")
    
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
    parser.add_argument("--sync_mode", type=str, default="async", choices=["async", "sync"],
                       help="'async': clients poll CheckSyncStatus (time-based); "
                            "'sync': clients sync every N big steps and the PS answers "
                            "update requests only after the round is aggregated")
    
    args = parser.parse_args()
    
    serve_ravan_parameter_server(
        args.rpc_master_port,
        args.rpc_num_workers, 
        args.sync_interval,
        args.log_folder,
        args.sync_mode,
    )