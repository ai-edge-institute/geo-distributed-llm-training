"""Per-client data sharding (YAML key ``data_shard``, issue #37).

``none`` (default) keeps the two legacy splits of the training data:
* pretraining: the token file is split across the FSDP ranks of one client (torchrun ``RANK`` of
  ``WORLD_SIZE``); single-process clients read the whole file; different clients differ only by their
  shuffle seed;
* finetuning: the training data is split across the RPC workers (``rpc_worker_rank`` of
  ``rpc_num_workers``), not across the FSDP ranks of one client.

``client``: one rule for both tasks. Every process owns the global shard
``rpc_worker_rank * world_size + rank`` of ``rpc_num_workers * world_size`` (a single-process client is
rank 0 of world 1), so the clients and the FSDP ranks of one client all see disjoint training data.
Validation data is never affected by ``data_shard`` (it keeps the legacy split of its task).
"""

DATA_SHARD_MODES = ("none", "client")


def client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size):
    """Global ``(shard, num_shards)`` of ``data_shard: client``; ``rank``/``world_size`` -1 = single process."""
    if rank < 0 or world_size < 1:
        rank, world_size = 0, 1
    return rpc_worker_rank * world_size + rank, rpc_num_workers * world_size


def training_shard(task_type, data_shard, rpc_worker_rank, rpc_num_workers, rank, world_size):
    """``(shard, num_shards)`` of the training data that the process ``rank`` of ``world_size`` (torchrun; -1, -1 or
    0, 1 for a single process) of the client ``rpc_worker_rank`` reads: the rule of ``data_shard`` and the task
    (``client``: the global shard; ``none``: pretraining splits across the FSDP ranks, finetuning across the RPC
    workers). Recorded in every checkpoint (``data.train_shard``, of rank 0) and checked by a resume."""
    if data_shard == "client":
        return client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size)
    if task_type == "finetune":
        return rpc_worker_rank, rpc_num_workers
    if rank < 0 or world_size < 1:
        return 0, 1
    return rank, world_size


def log_shard(logger, mode, shard, num_shards, items, unit, extra=""):
    """The one start-up line per process: ``data_shard=<mode> shard <g>/<n> (<items> <unit><extra>)``."""
    msg = f"data_shard={mode} shard {shard}/{num_shards} ({items} {unit}{extra})"
    print(msg)
    logger.info(msg)
