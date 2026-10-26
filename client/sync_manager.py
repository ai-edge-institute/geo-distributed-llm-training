"""Global synchronisation of a client with the parameter server.

Extracted from ``client/train.py`` (issue #6, T1.2) without behaviour changes:

* the sync decision: ``async`` asks the parameter server (``CheckSyncStatus``) on the master process and
  broadcasts the answer to the other FSDP ranks; ``sync`` counts big steps (``--sync_steps``) and
  all-reduces the readiness with ``MIN`` across the FSDP ranks;
* the round trip: build the payload (``task.sync_payload``), send it, receive the updated parameters,
  apply them to the local model and to ``global_sync_model`` (``task.apply_sync``), timing and telemetry
  fields.

Telemetry (``--enable_stats_upload``, contract v2): the master process reports once per round, after the
update is loaded, with the round's timing phases (``compute_time`` since the end of the previous round,
``up_time`` payload build + encode + upload, ``wait_time`` upload done -> first byte of the update,
``down_time`` first byte -> update parsed and loaded); hybrid LoRA adds the idle time (= ``wait_time``)
and the big steps of the round.

``global_sync_model`` is owned by the entry point and passed in; it is ``None`` on non-master ranks.

Parameter-server restart (``--ps_reconnect SECONDS``, single-process clients): when a call fails because the PS is
unreachable, was restarted (the session belongs to an earlier PS process) or dropped this client, the round is
abandoned: the client waits up to ``--ps_reconnect`` seconds for the PS, joins again (``JOIN_RECONNECT``) and resets
its local model and ``global_sync_model`` to the global model: the PS's (``GetLatestModelState``, as
``--restore_from_failure``), or, when the PS is a fresh process without a model, the one worker 0 uploads (its
``global_sync_model`` with its version, so the version numbering continues) and the other workers download. The local
big steps since the last sync are discarded (logged); ``sync()`` returns False (not a completed round).
"""

import gc
import time

import torch
import torch.distributed as dist

from client.parameter_client import (ParameterServerError, PSUnavailable, PSRefused, JOIN_RECONNECT,
                                     UPLOAD_INITIAL, DOWNLOAD_INITIAL)
from client.utils.utils import print_color
from shared.model_payload import initial_model_payload
from client.utils.training_utils import print_layer_params
from client.tasks.base_task import State


class SyncManager:
    """Decides when to synchronise and runs one round trip with the parameter server.

    State kept here (it was local to the training loop before):
      * ``big_steps_since_last_sync``: optimizer steps since the last sync (sent with the payload);
      * ``model_version``: the global model version the local model is based on (master process only;
        ``None`` on other ranks, where it was never defined).
    """

    def __init__(
        self,
        parameter_client,
        task,
        sync_mode,
        sync_steps,
        *,
        dist_training,
        master_process,
        device,
        logger,
        rpc_worker_rank,
        fstats=None,
        model_version=None,
        ps_reconnect=0.0,
        model_args=None,
    ):
        self.parameter_client = parameter_client
        self.task = task
        self.sync_mode = sync_mode
        self.sync_steps = sync_steps  # big steps between two syncs in sync mode (--sync_steps)
        self.dist_training = dist_training
        self.master_process = master_process
        self.device = device
        self.logger = logger
        self.rpc_worker_rank = rpc_worker_rank
        self.fstats = fstats
        self.model_version = model_version
        self.big_steps_since_last_sync = 0
        self._round_end = time.time()   # end of the previous round (telemetry compute_time)
        self._report_hybrid = getattr(getattr(task, "method", None), "value", None) == "hybrid_lora"
        self.ps_reconnect = float(ps_reconnect or 0.0)   # --ps_reconnect seconds (0: a PS failure ends the client)
        self.model_args = model_args                      # the YAML model section (a re-bootstrap's initial payload)
        self._rejoin_reason = None                        # a PS failure seen by CheckSyncStatus, handled by sync()

    def on_big_step(self):
        """Count one optimizer step (a "big step") since the last sync."""
        self.big_steps_since_last_sync += 1

    def should_sync(self):
        """The sync decision, called after every optimizer step on every rank."""
        # Determine whether to sync based on sync_mode
        if self.sync_mode == "async":
            should_sync = False
            if self.master_process:
                try:
                    should_sync = self.parameter_client.check_sync_status()
                except ParameterServerError as e:
                    if not self._can_reconnect(e):
                        raise
                    self._rejoin_reason = e   # sync() reconnects instead of running a round
                    should_sync = True
            if self.dist_training:
                sync_tensor = torch.tensor([should_sync], dtype=torch.bool, device=self.device)
                dist.broadcast(sync_tensor, src=0)
                should_sync = sync_tensor.item()
        elif self.sync_mode == "sync":
            local_ready = (self.big_steps_since_last_sync >= self.sync_steps)
            if self.dist_training:
                ready_tensor = torch.tensor([int(local_ready)], dtype=torch.int, device=self.device)
                dist.all_reduce(ready_tensor, op=dist.ReduceOp.MIN)
                should_sync = bool(ready_tensor.item())
            else:
                should_sync = local_ready
        else:
            raise ValueError(f"Unknown sync_mode: {self.sync_mode}")
        return should_sync

    def sync(self, model, global_sync_model, iter_num):
        """One global synchronisation round, called on every rank once ``should_sync()`` is true. Returns True when
        the round completed, False when a parameter-server failure replaced it by a reconnect (``--ps_reconnect``)."""
        if self.master_process:
            print_color(f"Global sync at iter {iter_num}", "cyan")
            self.logger.info(f"Global sync at iter {iter_num}")
        if self._rejoin_reason is not None:
            reason, self._rejoin_reason = self._rejoin_reason, None
            self._rejoin(model, global_sync_model, reason)
            return False
        round_start = time.time()

        payload = self.task.sync_payload(model, global_sync_model)

        updated_params = None
        new_version = None
        if self.master_process:
            try:
                round_trip = self._round_trip(payload)
            except ParameterServerError as e:
                if not self._can_reconnect(e):
                    raise
                self._rejoin(model, global_sync_model, e)
                return False
            updated_params, new_version, data_sent, data_received = round_trip

        start_time = time.time()
        self.task.apply_sync(model, global_sync_model, updated_params)
        if self.master_process:
            self.model_version = new_version
        end_time = time.time()
        model_loading_time = end_time - start_time

        # Memory cleanup
        gc.collect()
        torch.cuda.empty_cache()

        if self.master_process and self.fstats:
            self._report_round(round_start)

        if self.master_process:
            if self.task.log_sync_summary:
                print_color(
                    f"Synchronized with parameter server. "
                    f"Sent: {data_sent:.2f}MB, Received: {data_received:.2f}MB, "
                    f"New version: {new_version}",
                    "cyan",
                )
            if self.task.log_params_after_sync:
                print_color(f"Model parameters after global sync:")
                print_layer_params(
                    global_sync_model if self.dist_training else model,
                    self.rpc_worker_rank,
                    self.logger,
                )
            print(
                f"Time taken to load model parameters: {model_loading_time:.2f} seconds"
            )
            self.logger.info(
                f"Time taken to load model parameters: {model_loading_time:.2f} seconds"
            )
        self._end_round()
        return True

    def _round_trip(self, payload):
        """Master process: upload the payload, download the round's result; returns (update, version, MB sent,
        MB received)."""
        parameter_client = self.parameter_client
        round_trip_start_time = time.time()
        if isinstance(payload, State):
            # a State (RAVAN) payload goes through the state RPCs, uncompressed
            data_sent = parameter_client.send_ravan_state(
                payload, self.big_steps_since_last_sync, self.model_version
            )
            self.logger.info(
                f"Sent state to parameter server. Data sent: {data_sent:.2f} MB. "
                f"Total data sent: {parameter_client.total_data_sent:.2f} MB"
            )
            updated_params, new_version, data_received = (
                parameter_client.get_ravan_update()
            )
            self.logger.info(
                f"Received state update from parameter server. Data received: {data_received:.2f} MB. "
                f"Total data received: {parameter_client.total_data_received:.2f} MB"
            )
        else:
            names = getattr(payload, "names", None)
            if names is None:
                data_sent = parameter_client.send_gradients(
                    payload, self.big_steps_since_last_sync, self.model_version
                )
            else:
                data_sent = parameter_client.send_gradients(
                    payload, self.big_steps_since_last_sync, self.model_version, names=names
                )
            self.logger.info(
                f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                f"Total data sent: {parameter_client.total_data_sent:.2f} MB"
            )
            if parameter_client.last_send_stats is not None:
                self.logger.info(parameter_client.last_send_stats.encode_line("gradients"))
            updated_params, new_version, data_received = (
                parameter_client.get_updated_parameters()
            )
            self.logger.info(
                f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                f"Total data received: {parameter_client.total_data_received:.2f} MB"
            )
            if parameter_client.last_receive_stats is not None:
                self.logger.info(parameter_client.last_receive_stats.decode_line("parameters"))
        round_trip_duration = int((time.time() - round_trip_start_time) *1000)
        fstats = self.fstats
        if fstats:
            if parameter_client.last_send_stats is not None:
                fstats.set_compression_stats(parameter_client.last_send_stats)
            fstats.rtt_latest = round_trip_duration
            fstats.rtt_all += fstats.rtt_latest
            fstats.rtt_counter += 1
            fstats.data_received_tot = parameter_client.total_data_received
            fstats.data_sent_tot = parameter_client.total_data_sent
        return updated_params, new_version, data_sent, data_received

    # ---- parameter-server restart (--ps_reconnect)
    def _can_reconnect(self, error):
        """True when ``--ps_reconnect`` is on and ``error`` is one a new join can fix: the PS is unreachable, was
        restarted, or dropped this client (not a refusal of its settings, nor a second client with its rank)."""
        if self.ps_reconnect <= 0:
            return False
        if isinstance(error, PSUnavailable):
            return True
        return isinstance(error, PSRefused) and error.reason in ("restarted", "dropped")

    def _say(self, message, color="yellow"):
        print_color(message, color)
        self.logger.info(message)

    def _rejoin(self, model, global_sync_model, error):
        """Reconnect, join again and reset the local model and ``global_sync_model`` to the global model."""
        client = self.parameter_client
        discarded = self.big_steps_since_last_sync
        self._say(str(error), "red")
        self._say(f"Reconnecting to the parameter server {client.target} (up to {self.ps_reconnect:g} s, "
                  f"--ps_reconnect)")
        if isinstance(error, PSUnavailable):
            client.reconnect(self.ps_reconnect)
        join = client.join(JOIN_RECONNECT)
        if join.action == UPLOAD_INITIAL:
            version = self.model_version
            size = client.send_initial_model(initial_model_payload(global_sync_model, version, self.model_args))
            state = global_sync_model.state_dict()
            how = (f"the parameter server had no model; re-bootstrapped it with this worker's last global model "
                   f"(version {version}, {size:.2f} MB)")
        elif join.action == DOWNLOAD_INITIAL:
            payload, version, size = client.get_initial_model()
            state = payload["state"]
            how = f"downloaded the model the parameter server was re-bootstrapped with (version {version}, {size:.2f} MB)"
        else:
            state, version, size = client.get_latest_model_state()
            how = f"adopted the parameter server's model (version {version}, {size:.2f} MB)"
        self.task.reset_to_global(model, global_sync_model, state)
        previous, self.model_version = self.model_version, version
        self._say(f"Rejoined the parameter server {client.target} as worker {self.rpc_worker_rank} (session "
                  f"{join.session}): {how}; local model reset to it (version {previous} -> {version}), "
                  f"{discarded} local big steps discarded")
        self._end_round()

    def _end_round(self):
        self.big_steps_since_last_sync = 0
        self._round_end = time.time()

    def _report_round(self, round_start):
        """Telemetry of one sync round (master process, --enable_stats_upload)."""
        fstats = self.fstats
        mark = getattr(self.parameter_client, "last_timing", {}) or {}
        now = time.time()
        send_end = mark.get("send_end", round_start)
        first = mark.get("first_chunk", send_end)
        wait = max(first - send_end, 0.0)
        fstats.set_sync_timing(
            compute_time=max(round_start - self._round_end, 0.0),
            up_time=max(send_end - round_start, 0.0),
            wait_time=wait,
            down_time=max(now - first, 0.0),
        )
        if self._report_hybrid:
            fstats.set_hybrid(wait * 1000.0, self.big_steps_since_last_sync)
        fstats.report(synced=True)
