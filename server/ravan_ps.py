"""Parameter server of the finetuning tasks (issue #12, 3b.3): named pseudo-gradients (LoRA, hybrid
LoRA) and RAVAN states.

Carried over from the finetuning branch's ``server/parameter_server.py`` (refactor-phase2 before the
merge with main), as a subclass of the pretraining ``ParameterServer`` that keeps its logger set-up and
log format but has its own round state:

* ``ReceiveGradients``: a payload with ``names`` (one pseudo-gradient ``global - local`` per trainable
  parameter); when every worker has sent, the deltas of each parameter are averaged over the workers
  that sent it and applied to the global state with SGD, lr 1.0 (new global = mean of the local values).
  ``SendUpdatedParameters`` returns the whole global state; the client loads the parameters it sent.
* ``ReceiveRavanState`` / ``SendRavanUpdate``: the RAVAN products ``s_i * R_i``; the update is their mean
  per ``lora_R_`` parameter (the client loads it into R and resets the scaling to 1).
* ``--sync_mode sync`` (step-based clients): ``SendUpdatedParameters`` / ``SendRavanUpdate`` answer only
  after the round the caller contributed to is aggregated (600 s timeout); ``async`` (default): the clients
  poll ``CheckSyncStatus`` (time-based, every ``--sync_interval`` seconds).
* Stale updates (``sync`` mode, issue #40): an upload based on an older model version is discarded with a
  log line (``stale_updates`` in telemetry); its sender gets the current global state.
* ``--round_timeout SEC`` (``sync`` mode only; 0 = off): a timer starts at the first upload of a round;
  when it expires the uploads that arrived are aggregated and the version advances.
* The initial model comes from worker 0 (``NegotiateInitialUpload`` allows worker 0 only) and is handed
  to the other workers as uploaded.

Multi-PS all-reduce is pretraining-only (the entry point refuses the multi-PS flags for finetuning).
"""

import io
import threading
import time
from concurrent import futures
from typing import Dict

import grpc
import torch

import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc

from server.parameter_server import ParameterServer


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


class RavanParameterServer(ParameterServer):
    """Finetuning PS: named pseudo-gradients (lora, hybrid_lora) and RAVAN states (ravan).

    It does not run the pretraining phase machine of ``ParameterServer`` (whose ``__init__`` is not
    called): it reuses its logger (``setup_logger``, ``log_and_print``) and overrides every RPC.
    """

    def __init__(self, num_workers, sync_interval, log_folder, use_low_precision=False,
                 sync_mode="async", sync_wait_timeout=600.0, adaptation=None, telemetry=None, round_timeout=0.0):
        self.rpc_num_workers = num_workers
        self.telemetry = telemetry   # client.utils.telemetry.PSRoundStats (--enable_stats_upload) or None
        self.sync_interval = sync_interval
        self.setup_logger(log_folder)
        # 'async': clients poll CheckSyncStatus (time-based, unchanged behaviour).
        # 'sync': clients sync every N big steps (client --sync_mode sync); the PS
        # then answers SendUpdatedParameters/SendRavanUpdate only after the round
        # that the asking client contributed to has been aggregated.
        self.sync_mode = sync_mode
        self.sync_wait_timeout = sync_wait_timeout
        self.adaptation = adaptation
        # Round timeout (issue #40; sync mode only, the entry point refuses it in async mode). The timer of
        # the pending round carries _round_token; an aggregation bumps the token, so a late timer is a no-op.
        self.round_timeout = float(round_timeout or 0.0)
        self._round_timer = None
        self._round_token = 0
        if self.round_timeout > 0:
            self.logger.info(f"Round timeout: {self.round_timeout:g}s from the first upload of a round")
            if telemetry is not None:
                telemetry.report_stale = True
        self.use_low_precision = use_low_precision
        if use_low_precision:
            self.logger.warning("--use_low_precision has no effect on the finetuning PS (states are sent as received)")

        # Multi-PS is pretraining-only (refused by the entry point); cleanup_distributed() is a no-op
        self.enable_ps_allreduce = False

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
        self.init_condition = threading.Condition(self.lock)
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
        data = torch.load(buffer, map_location='cpu', weights_only=False)
        size_mb = buffer.getbuffer().nbytes / (1024 * 1024)
        return data, size_mb

    def _serialize_and_chunk_data(self, data, chunk_size=1024*1024):
        buffer = io.BytesIO()
        torch.save(data, buffer)
        payload = buffer.getvalue()

        for i in range(0, len(payload), chunk_size):
            yield payload[i:i+chunk_size]

    # ==================== Named pseudo-gradients (lora, hybrid_lora) ====================

    def ReceiveGradients(self, request_iterator, context):
        """Receive the named pseudo-gradients of one worker."""
        try:
            data, size_mb = self._deserialize_chunked_data(request_iterator)

            with self.lock:
                if 'names' not in data:
                    raise ValueError(
                        "gradient payload without 'names': this PS needs the client to send "
                        "the parameter name of every pseudo-gradient"
                    )
                self.total_data_received += size_mb
                if self.telemetry is not None:
                    self.telemetry.received(round(size_mb * 1024 * 1024))
                if self._discard_stale(data['model_version'], context):
                    return parameter_server_pb2.EmptyResponse()
                # one {parameter name: pseudo-gradient} dict per worker
                self.accumulated_gradients.append(dict(zip(data['names'], data['grads'])))
                self.gradient_versions.append(data['model_version'])

                self.logger.info(
                    f"Received gradients ({size_mb:.2f}MB) - "
                    f"Total accumulated: {len(self.accumulated_gradients)}/{self.rpc_num_workers}"
                )

                if len(self.accumulated_gradients) >= self.rpc_num_workers:
                    self._aggregate_gradients()
                elif len(self.accumulated_gradients) == 1:
                    self._arm_round_timer(self._aggregate_gradients, lambda: len(self.accumulated_gradients))

            return parameter_server_pb2.EmptyResponse()

        except Exception as e:
            self.logger.error(f"Error receiving gradients: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.EmptyResponse()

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

            sent = 0
            for chunk in self._serialize_and_chunk_data(data):
                sent += len(chunk)
                yield parameter_server_pb2.ParameterResponse(parameter_chunk=chunk)
            self._telemetry_sent(sent)

        except Exception as e:
            self.logger.error(f"Error sending parameters: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

    def _aggregate_gradients(self):
        if not self.accumulated_gradients:
            return
        self._cancel_round_timer()

        self.logger.info("Aggregating LoRA gradients...")

        # Average the pseudo-gradients (global - local) of every parameter over the
        # workers that sent it and apply them with SGD, lr 1.0, as the pretraining PS
        # does: the new global value is the mean of the workers' local values.
        if self.telemetry is not None:
            self.telemetry.aggregated(len(self.accumulated_gradients))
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

    # ==================== RAVAN states ====================

    def ReceiveRavanState(self, request_iterator, context):
        try:
            data, size_mb = self._deserialize_chunked_data(request_iterator)

            with self.lock:
                self.total_data_received += size_mb
                if self.telemetry is not None:
                    self.telemetry.received(round(size_mb * 1024 * 1024))
                if self._discard_stale(data['version'], context):
                    return parameter_server_pb2.EmptyResponse()
                self.accumulated_ravan_states.append(data['ravan_state'])
                self.ravan_versions.append(data['version'])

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
                elif len(self.accumulated_ravan_states) == 1:
                    self._arm_round_timer(self._aggregate_ravan_states, lambda: len(self.accumulated_ravan_states))

            return parameter_server_pb2.EmptyResponse()

        except Exception as e:
            self.logger.error(f"Error receiving RAVAN state: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.EmptyResponse()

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

            sent = 0
            for chunk in self._serialize_and_chunk_data(data):
                sent += len(chunk)
                yield parameter_server_pb2.RavanUpdateResponse(payload=chunk)
            self._telemetry_sent(sent)

        except Exception as e:
            self.logger.error(f"Error sending RAVAN update: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

    def _aggregate_ravan_states(self):
        """Aggregate RAVAN states from all clients."""
        if not self.accumulated_ravan_states:
            return
        self._cancel_round_timer()

        self.logger.info(f"Aggregating RAVAN states from {len(self.accumulated_ravan_states)} clients...")

        for i, state in enumerate(self.accumulated_ravan_states):
            self.logger.debug(f"Client {i} RAVAN parameters: {len(state)} params")

        if self.telemetry is not None:
            self.telemetry.aggregated(len(self.accumulated_ravan_states))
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

    # ==================== Stale updates and the round timeout (issue #40) ====================

    def _discard_stale(self, version, context):
        """Sync mode, called with self.lock held: True (and logged, counted) when the upload is based on an
        older model version than the current one. Its sender then fetches the current state. Async mode
        aggregates whatever arrives, as before."""
        if self.sync_mode != "sync" or version == self.model_version:
            return False
        self.logger.info(f"Round {self.model_version + 1}: discarded stale update from worker {context.peer()} "
                         f"(version {version} < {self.model_version})")
        if self.telemetry is not None:
            self.telemetry.stale()
        return True

    def _arm_round_timer(self, aggregate, pending):
        """Called with self.lock held by the first upload of a round (round timeout on): when the timer
        expires and the round is still pending, ``aggregate()`` merges the ``pending()`` uploads it has."""
        if self.round_timeout <= 0:
            return
        self._round_token += 1
        token = self._round_token

        def expire():
            with self.lock:
                if token != self._round_token or pending() == 0:
                    return
                self.logger.info(f"Round {self.model_version + 1}: aggregated {pending()}/{self.rpc_num_workers} "
                                 f"workers after timeout")
                aggregate()

        self._round_timer = threading.Timer(self.round_timeout, expire)
        self._round_timer.daemon = True
        self._round_timer.start()

    def _cancel_round_timer(self):
        if self._round_timer is not None:
            self._round_timer.cancel()
            self._round_timer = None
        self._round_token += 1

    def _wait_for_round(self, predicate, what):
        """Sync mode only; called with self.lock held. Block until the pending round is aggregated."""
        if not self.round_condition.wait_for(predicate, timeout=self.sync_wait_timeout):
            self.logger.warning(
                f"Sync mode: waited {self.sync_wait_timeout:.0f}s for the round to complete; "
                f"sending the current {what} (version {self.model_version})"
            )

    # ==================== Common RPCs ====================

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
                self.init_condition.notify_all()

            return parameter_server_pb2.EmptyResponse()

        except Exception as e:
            self.logger.error(f"Error receiving initial model: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return parameter_server_pb2.EmptyResponse()

    def SendInitialModel(self, request, context):
        """Send initial moel to clients."""
        try:
            with self.lock:
                # Wait for worker 0's upload, as the pretraining PS does (the client tries once)
                self.init_condition.wait_for(lambda: self.initial_model is not None, timeout=self.sync_wait_timeout)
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

    def _telemetry_sent(self, nbytes):
        if self.telemetry is not None:
            with self.lock:
                self.telemetry.sent(nbytes)

    def NotifyParametersReceived(self, request, context):
        """Acknowledge that parameters were received by client."""
        if self.telemetry is not None:
            with self.lock:
                self.telemetry.notified(self.rpc_num_workers)
        return parameter_server_pb2.EmptyResponse()

    def NotifyInitialModelReceived(self, request, context):
        """Acknowledge that initial model was received by client."""
        return parameter_server_pb2.EmptyResponse()

    def NotifyModelStateReceived(self, request, context):
        """Acknowledge that model state was received by client."""
        return parameter_server_pb2.EmptyResponse()

    def NegotiateInitialUpload(self, request, context):
        """Only worker 0 uploads the initial model (the client asks before uploading)."""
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


def serve_finetune(rpc_master_port, rpc_num_workers, sync_interval, log_folder, use_low_precision=False,
                   sync_mode="async", adaptation=None, telemetry=None, round_timeout=0.0):
    """Start the finetuning PS (``--task_type finetune``) and log its statistics every minute."""
    # The sync-mode waits block in handler threads: keep more threads than clients
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    parameter_server = RavanParameterServer(rpc_num_workers, sync_interval, log_folder, use_low_precision,
                                            sync_mode=sync_mode, adaptation=adaptation, telemetry=telemetry,
                                            round_timeout=round_timeout)
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(parameter_server, server)

    listen_addr = f'[::]:{rpc_master_port}'
    server.add_insecure_port(listen_addr)

    logger = parameter_server.logger
    logger.info(f"Starting RAVAN Parameter Server on {listen_addr}")
    logger.info(f"Configuration: workers={rpc_num_workers}, sync_interval={sync_interval}s, sync_mode={sync_mode}"
                + (f", adaptation={adaptation}" if adaptation else "")
                + (f", round_timeout={round_timeout:g}s" if round_timeout else ""))

    server.start()

    try:
        while True:
            time.sleep(60)  # Print stats every minute
            stats = parameter_server.get_statistics()
            logger.info(f"Server stats: {stats}")

    except KeyboardInterrupt:
        logger.info("Shutting down parameter server...")
        server.stop(0)
    finally:
        if telemetry is not None:
            telemetry.close()
