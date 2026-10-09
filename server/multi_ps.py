"""Multi-PS all-reduce (pretraining-only infrastructure).

Several parameter servers, each serving its own clients, keep one model by averaging their
parameters over a gloo process group (CPU) every ``--ps_sync_interval`` client-PS rounds.
PS rank 0 receives the initial model from worker 0 and broadcasts it to the other PS ranks.

The functions here hold no servicer state: the phase machine, the counters and the log lines
stay in ``server.parameter_server.ParameterServer``, which calls them through thin delegates.
The optional keyword-only hooks let the servicer write its log lines at their original places
(after the barrier, between the all-reduce and the copy-back) and count the received bytes.
"""
import io
import os
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn


def setup_pytorch_distributed(ps_rank: int, num_ps: int, master_addr: str, master_port: int) -> None:
    """Join the gloo (CPU) process group of the parameter servers as rank ``ps_rank`` of ``num_ps``."""
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['WORLD_SIZE'] = str(num_ps)
    os.environ['RANK'] = str(ps_rank)

    dist.init_process_group(
        backend='gloo',  # CPU backend
        rank=ps_rank,
        world_size=num_ps
    )


def perform_model_allreduce(model: nn.Module, num_ps: int, *,
                            after_barrier: Optional[Callable[[], None]] = None,
                            after_allreduce: Optional[Callable[[], None]] = None) -> None:
    """Average the parameters of ``model`` over all parameter servers, in place.

    Waits for every PS (barrier), sums each parameter with ``all_reduce`` (CPU tensors for gloo),
    divides by ``num_ps`` and copies the averages back onto the parameters' devices.
    ``after_barrier`` runs once every PS has arrived, ``after_allreduce`` before the copy-back.
    """
    dist.barrier()  # Block until all PSs are ready
    if after_barrier is not None:
        after_barrier()

    # Current model parameters as CPU tensors (gloo)
    model_params = [param.data.cpu() for param in model.parameters()]

    # All-reduce with SUM, then average
    for param_tensor in model_params:
        dist.all_reduce(param_tensor, op=dist.ReduceOp.SUM)
        param_tensor /= num_ps
    if after_allreduce is not None:
        after_allreduce()

    # Update the model with the averaged parameters
    for param, avg_param in zip(model.parameters(), model_params):
        param.data.copy_(avg_param.to(param.device))


def cleanup_distributed() -> None:
    """Destroy the process group of the parameter servers if it exists."""
    if dist.is_initialized():
        dist.destroy_process_group()


def receive_initial_model_from_ps0(*, stats: Optional[dict] = None) -> nn.Module:
    """Block until PS rank 0 broadcasts the serialized initial model and return it, loaded on CPU.

    When ``stats`` is given, ``stats["bytes"]`` is set to the size of the received payload.
    """
    obj_list = [None]
    # Blocks until PS0 broadcasts the serialized initial model bytes
    dist.broadcast_object_list(obj_list, src=0)
    serialized_model = obj_list[0]
    assert isinstance(serialized_model, (bytes, bytearray)), "Expected serialized model bytes from PS0"
    if stats is not None:
        stats["bytes"] = len(serialized_model)

    buffer = io.BytesIO(serialized_model)
    return torch.load(buffer, map_location='cpu', weights_only=False)
