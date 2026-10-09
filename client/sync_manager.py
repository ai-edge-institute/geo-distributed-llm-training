"""Global synchronisation of a client with the parameter server.

Extracted from ``client/train.py`` (issue #6, T1.2) without behaviour changes:

* the sync decision: ``async`` asks the parameter server (``CheckSyncStatus``) on the master process and
  broadcasts the answer to the other FSDP ranks; ``sync`` counts big steps (``--sync_interval``) and
  all-reduces the readiness with ``MIN`` across the FSDP ranks;
* the round trip: build the payload, send it, receive the updated parameters, apply them to the local
  model and to ``global_sync_model``, timing and telemetry fields.

``global_sync_model`` is owned by the entry point and passed in; it is ``None`` on non-master ranks.
"""

import gc
import time

import torch
import torch.distributed as dist

# FSDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
)

# Import distributed checkpoint utilities
import torch.distributed.checkpoint.state_dict as dcp_state_dict

from client.utils.utils import print_color
from client.utils.training_utils import print_layer_params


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
        sync_mode,
        sync_interval,
        *,
        dist_training,
        master_process,
        device,
        logger,
        rpc_worker_rank,
        fstats=None,
        model_version=None,
    ):
        self.parameter_client = parameter_client
        self.sync_mode = sync_mode
        self.sync_interval = sync_interval
        self.dist_training = dist_training
        self.master_process = master_process
        self.device = device
        self.logger = logger
        self.rpc_worker_rank = rpc_worker_rank
        self.fstats = fstats
        self.model_version = model_version
        self.big_steps_since_last_sync = 0

    def on_big_step(self):
        """Count one optimizer step (a "big step") since the last sync."""
        self.big_steps_since_last_sync += 1

    def should_sync(self):
        """The sync decision, called after every optimizer step on every rank."""
        # Determine whether to sync based on sync_mode
        if self.sync_mode == "async":
            should_sync = False
            if self.master_process:
                should_sync = self.parameter_client.check_sync_status()
            if self.dist_training:
                sync_tensor = torch.tensor([should_sync], dtype=torch.bool, device=self.device)
                dist.broadcast(sync_tensor, src=0)
                should_sync = sync_tensor.item()
        elif self.sync_mode == "sync":
            local_ready = (self.big_steps_since_last_sync >= self.sync_interval)
            if self.dist_training:
                ready_tensor = torch.tensor([int(local_ready)], dtype=torch.int, device=self.device)
                dist.all_reduce(ready_tensor, op=dist.ReduceOp.MIN)
                should_sync = bool(ready_tensor.item())
            else:
                should_sync = local_ready
        else:
            raise ValueError(f"Unknown sync_mode: {self.sync_mode}")
        return should_sync

    def build_payload(self, model, global_sync_model):
        """Pseudo-gradient payload: ``global_sync_model`` minus the current local state (master only).

        Gathers the full state on every rank (an FSDP collective); returns the list of tensors on the
        master process and ``None`` elsewhere. On a single process the model is moved to the CPU.
        """
        if self.dist_training:
            save_policy = FullStateDictConfig(
                offload_to_cpu=True, rank0_only=True
            )
            with FSDP.state_dict_type(
                model, StateDictType.FULL_STATE_DICT, save_policy
            ):
                cpu_state = model.state_dict()
        else:
            cpu_state = model.to(
                "cpu"
            ).state_dict()  # copy the model state to CPU

        if not self.master_process:
            return None
        # Set the global_sync_model gradients to be the difference between model and model_copy_copy
        for (name1, param1), (name2, param2) in zip(
            global_sync_model.named_parameters(), cpu_state.items()
        ):
            assert name1 == name2, "Model parameters do not match"
            # print the device placement of the parameters
            param1.grad = param1.data.clone().detach() - param2.data.clone().detach().to(
                "cpu"
            )  # it seems that when we only have one shard, the `cpu_state` is on GPU, so we need to move it to CPU
        grads = [
            param.grad for param in global_sync_model.parameters()
        ]
        return grads

    def apply_update(self, model, global_sync_model, updated_params):
        """Load the parameters received from the parameter server into the model and ``global_sync_model``."""
        if self.dist_training:
            # Perform in-place update of FSDP model parameters using DCP approach
            # Use distributed checkpoint state_dict utilities for proper FSDP parameter synchronization
            # Based on PyTorch DCP tutorial: all ranks participate, master provides updated params
            if self.master_process:
                # Master process: prepare the updated parameters and set state dict
                dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict=updated_params,
                    options=dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
                )
                global_sync_model.load_state_dict(updated_params)
            else:
                # Non-master processes: provide empty model state dict
                # DCP will handle parameter distribution automatically
                results = dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict={},
                    options=dcp_state_dict.StateDictOptions(strict=False, full_state_dict=True, broadcast_from_rank0=True)
                )
                print(results)
        else:
            model.load_state_dict(updated_params)
            model.to(self.device)
            global_sync_model.load_state_dict(updated_params)

    def sync(self, model, global_sync_model, iter_num):
        """One global synchronisation round, called on every rank once ``should_sync()`` is true."""
        if self.master_process:
            print_color(f"Global sync at iter {iter_num}", "cyan")
            self.logger.info(f"Global sync at iter {iter_num}")

        grads = self.build_payload(model, global_sync_model)

        updated_params = None
        new_version = None
        if self.master_process:
            parameter_client = self.parameter_client
            round_trip_start_time = time.time()
            data_sent = parameter_client.send_gradients(
                grads, self.big_steps_since_last_sync, self.model_version
            )
            self.logger.info(
                f"Sent gradients to parameter server. Data sent: {data_sent:.2f} MB. "
                f"Total data sent: {parameter_client.total_data_sent:.2f} MB"
            )
            updated_params, new_version, data_received = (
                parameter_client.get_updated_parameters()
            )
            self.logger.info(
                f"Received updated parameters from parameter server. Data received: {data_received:.2f} MB. "
                f"Total data received: {parameter_client.total_data_received:.2f} MB"
            )
            round_trip_duration = int((time.time() - round_trip_start_time) *1000)
            fstats = self.fstats
            if fstats:
                fstats.rtt_latest = round_trip_duration
                fstats.rtt_all += fstats.rtt_latest
                fstats.rtt_counter += 1
                fstats.data_received_tot = parameter_client.total_data_received
                fstats.data_sent_tot = parameter_client.total_data_sent
                fstats.report()

        start_time = time.time()
        self.apply_update(model, global_sync_model, updated_params)
        if self.master_process:
            self.model_version = new_version
        end_time = time.time()
        model_loading_time = end_time - start_time

        # Memory cleanup
        gc.collect()
        torch.cuda.empty_cache()

        if self.master_process:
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
        self.big_steps_since_last_sync = 0
