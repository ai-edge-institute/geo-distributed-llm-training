"""Dataset and DataLoader builders of both tasks (survey finding 11).

The split rules stay with the tasks and are passed in: which shard of the training file a process reads
(``data_shard``: pretraining splits across the FSDP ranks of one client, finetuning across the RPC workers;
``client`` = the global shard of ``client/utils/data_shard.py``) and which shard of the validation file
(pretraining: the FSDP rank, finetuning: the RPC worker).
"""

import os

from torch.utils.data import DataLoader

from client.utils.IterableTextDataset import IterableTextDataset
from client.utils.data_shard import log_shard


def build_text_datasets(config, logger, base_seed, *, train_shard, val_shard):
    """``(train_dataset, val_dataset)``: ``IterableTextDataset`` windows of ``config.model.block_size`` tokens
    over ``client/data/<dataset>/{train,val}.bin``, the training split shuffled with ``base_seed``.

    ``train_shard`` / ``val_shard`` are ``(rank, world_size)`` of the split (``-1, -1``: the whole file). Writes
    the ``data_shard=...`` line of the training shard (a whole file is shard 0/1).
    """
    data_dir = os.path.join("client/data", config.dataset)
    train_rank, train_world = train_shard
    val_rank, val_world = val_shard
    train_dataset = IterableTextDataset(
        os.path.join(data_dir, "train.bin"),
        config.model.block_size,
        "train",
        logger=logger,
        shuffle=True,
        base_seed=base_seed,
        rank=train_rank,
        world_size=train_world,
        model_name=config.model.name,
    )
    sharded = train_rank != -1 and train_world != -1
    log_shard(logger, config.data_shard, train_rank if sharded else 0, train_world if sharded else 1,
              train_dataset.data_len, "windows",
              f", window starts [{train_dataset.start_idx}, {train_dataset.start_idx + train_dataset.data_len})")
    val_dataset = IterableTextDataset(
        os.path.join(data_dir, "val.bin"),
        config.model.block_size,
        "val",
        logger=logger,
        rank=val_rank,
        world_size=val_world,
        model_name=config.model.name,
    )
    return train_dataset, val_dataset


def build_dataloaders(config, train_dataset, val_dataset, *, dataloader_workers=8, shuffle_train=False):
    """``(train_loader, val_loader)`` with ``config.batch_size`` / ``config.eval_batch_size``.

    ``dataloader_workers`` loader processes (persistent when there are any) on CUDA and on the CPU alike, so the
    data order is the same; pinned memory on CUDA only. ``shuffle_train`` shuffles the training loader (a
    map-style dataset; the sampler draws from the global torch generator); the validation loader never shuffles.
    """
    device_type = "cuda" if "cuda" in config.device else "cpu"
    common = dict(num_workers=dataloader_workers, persistent_workers=dataloader_workers > 0)
    if device_type == "cuda":
        common["pin_memory"] = True
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=shuffle_train, **common)
    val_loader = DataLoader(val_dataset, batch_size=config.eval_batch_size, shuffle=False, **common)
    return train_loader, val_loader
