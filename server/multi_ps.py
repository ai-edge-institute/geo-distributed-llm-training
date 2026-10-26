"""Multi-PS all-reduce (pretraining-only infrastructure).

Several parameter servers, each serving its own clients, keep one model by averaging their
parameters over a gloo process group (CPU) every ``--ps_sync_interval`` client-PS rounds.
PS rank 0 receives the initial model from worker 0 and broadcasts it to the other PS ranks.

The functions here hold no servicer state: the phase machine, the counters and the log lines
stay in ``server.parameter_server.ParameterServer``, which calls them through thin delegates.
The optional keyword-only hooks let the servicer write its log lines at their original places
(after the barrier, between the all-reduce and the copy-back) and count the received bytes.

Every wait is bounded (``--ps_sync_timeout``, the process group's timeout): a parameter server that
does not arrive makes the others raise, and the servicer stops with an error instead of hanging.
"""
import datetime
import os
from typing import Callable, Iterable, Optional

import torch
import torch.distributed as dist


def setup_pytorch_distributed(ps_rank: int, num_ps: int, master_addr: str, master_port: int,
                              timeout_s: float = 1800.0) -> None:
    """Join the gloo (CPU) process group of the parameter servers as rank ``ps_rank`` of ``num_ps``; its
    collectives (the initial-model broadcast, the all-reduce) give up after ``timeout_s`` seconds."""
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['WORLD_SIZE'] = str(num_ps)
    os.environ['RANK'] = str(ps_rank)

    dist.init_process_group(
        backend='gloo',  # CPU backend
        rank=ps_rank,
        world_size=num_ps,
        timeout=datetime.timedelta(seconds=timeout_s),
    )


def perform_model_allreduce(params: Iterable[torch.Tensor], num_ps: int, *, timeout_s: float = 1800.0,
                            after_barrier: Optional[Callable[[], None]] = None,
                            after_allreduce: Optional[Callable[[], None]] = None) -> None:
    """Average the parameter tensors ``params`` (the model's, in a fixed order) over all parameter servers, in place.

    Waits for every PS (a monitored barrier: it raises, naming the missing ranks, after ``timeout_s`` seconds),
    sums each parameter with ``all_reduce`` (CPU tensors for gloo), divides by ``num_ps`` and copies the averages
    back onto the parameters' devices. ``after_barrier`` runs once every PS has arrived, ``after_allreduce``
    before the copy-back.
    """
    params = list(params)
    dist.monitored_barrier(timeout=datetime.timedelta(seconds=timeout_s), wait_all_ranks=True)
    if after_barrier is not None:
        after_barrier()

    # Current model parameters as CPU tensors (gloo)
    model_params = [param.data.cpu() for param in params]

    # All-reduce with SUM, then average
    for param_tensor in model_params:
        dist.all_reduce(param_tensor, op=dist.ReduceOp.SUM)
        param_tensor /= num_ps
    if after_allreduce is not None:
        after_allreduce()

    # Update the model with the averaged parameters
    for param, avg_param in zip(params, model_params):
        param.data.copy_(avg_param.to(param.device))


def cleanup_distributed() -> None:
    """Destroy the process group of the parameter servers if it exists."""
    if dist.is_initialized():
        dist.destroy_process_group()


def broadcast_initial_model(serialized: bytes) -> None:
    """PS rank 0: send the serialized initial model to the other parameter servers (its length, then its bytes as a
    uint8 tensor: no pickle between the parameter servers either)."""
    data = torch.frombuffer(bytearray(serialized), dtype=torch.uint8)
    dist.broadcast(torch.tensor([data.numel()], dtype=torch.int64), src=0)
    dist.broadcast(data, src=0)


def receive_initial_model_from_ps0(*, stats: Optional[dict] = None) -> bytes:
    """Block until PS rank 0 broadcasts the serialized initial model (the initial-model payload of the bootstrap
    client, ``shared/model_payload.py``; ``broadcast_initial_model``) and return its bytes; the caller loads them
    with ``weights_only=True``. Bounded by the process group's timeout.

    When ``stats`` is given, ``stats["bytes"]`` is set to the size of the received payload.
    """
    size = torch.zeros(1, dtype=torch.int64)
    dist.broadcast(size, src=0)
    data = torch.empty(int(size.item()), dtype=torch.uint8)
    dist.broadcast(data, src=0)
    serialized = data.numpy().tobytes()
    if stats is not None:
        stats["bytes"] = len(serialized)
    return serialized
