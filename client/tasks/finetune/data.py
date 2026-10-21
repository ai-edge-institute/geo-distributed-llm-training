"""Finetuning data (issue #12, 3b.2): text generation on a tokenised ``.bin`` corpus and extractive
question answering on a tokenised SQuAD split.

Carried over from ``init_dataloader`` of the finetuning branch's ``client/train.py`` (refactor-phase2
before the merge with main); the data order is unchanged:

* ``data_shard: none`` (default): the data is split across the RPC workers (``rpc_worker_rank`` of
  ``rpc_num_workers``), not across the FSDP ranks of one client; ``data_shard: client``: the training data is
  split into the global shard ``rpc_worker_rank * world_size + rank`` of ``rpc_num_workers * world_size``
  (``client/utils/data_shard.py``); the validation data keeps the RPC split in both modes;
* text generation: ``IterableTextDataset`` on ``client/data/<dataset>/{train,val}.bin``, the training split
  shuffled with ``base_seed``;
* question answering: ``torch.load`` of ``client/data/<dataset>/{train,val}_<model>.bin`` (written by
  ``client/data/squad/prepare.py``), contiguous per-worker slices, the training loader shuffled
  (``shuffle=True``: the sampler draws from the global torch generator);
* 8 loader workers with persistent workers on CUDA. On the CPU the loaders keep the workers (the branch
  passed ``persistent_workers=True`` with no workers, which the DataLoader refuses).
"""

import os

import torch
from torch.utils.data import DataLoader

from client.utils.IterableTextDataset import IterableTextDataset
from client.utils.config import FinetuneTaskEnum
from client.utils.data_shard import client_shard, log_shard


def build_finetune_datasets(config, base_seed, rpc_worker_rank, rpc_num_workers, logger, rank=-1, world_size=-1):
    """Return ``(train_dataset, val_dataset)`` for ``config.finetune_task``; ``rank``/``world_size`` are the
    torchrun ones (-1 without torchrun), used only by ``data_shard: client``."""
    if config.data_shard == "client":
        train_rank, train_world = client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size)
    else:
        train_rank, train_world = rpc_worker_rank, rpc_num_workers
    if config.finetune_task == FinetuneTaskEnum.text_generation:
        data_dir = os.path.join("client/data", config.dataset)
        train_file_path = os.path.join(data_dir, "train.bin")
        val_file_path = os.path.join(data_dir, "val.bin")

        train_dataset = IterableTextDataset(
            train_file_path,
            config.model.block_size,
            "train",
            logger=logger,
            model_name=config.model.name,
            shuffle=True,
            base_seed=base_seed,
            rank=train_rank,
            world_size=train_world,
        )
        log_shard(logger, config.data_shard, train_rank, train_world, train_dataset.data_len, "windows",
                  f", window starts [{train_dataset.start_idx}, {train_dataset.start_idx + train_dataset.data_len})")
        val_dataset = IterableTextDataset(
            val_file_path,
            config.model.block_size,
            "val",
            logger=logger,
            model_name=config.model.name,
            rank=rpc_worker_rank,
            world_size=rpc_num_workers,
        )
    elif config.finetune_task == FinetuneTaskEnum.question_answering:
        data_dir = os.path.join("client/data", config.dataset)
        model_name = config.model.name.value if hasattr(config.model.name, "value") else str(config.model.name)
        train_file_path = os.path.join(data_dir, f"train_{model_name}.bin")
        val_file_path = os.path.join(data_dir, f"val_{model_name}.bin")

        # Load full datasets
        full_train_dataset = torch.load(train_file_path, weights_only=False)
        full_val_dataset = torch.load(val_file_path, weights_only=False)

        # Split the training data into the shard of this process (none: the RPC worker) and the validation
        # data between the RPC workers
        total_train_samples = len(full_train_dataset)
        train_start_idx, train_end_idx = 0, total_train_samples
        if train_world > 1:
            train_start_idx = (total_train_samples * train_rank) // train_world
            train_end_idx = (total_train_samples * (train_rank + 1)) // train_world
            train_indices = list(range(train_start_idx, train_end_idx))
            train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
        else:
            train_dataset = full_train_dataset
        log_shard(logger, config.data_shard, train_rank, train_world, len(train_dataset), "examples",
                  f", examples [{train_start_idx}, {train_end_idx})")

        if rpc_num_workers > 1:
            total_val_samples = len(full_val_dataset)

            val_start_idx = (total_val_samples * rpc_worker_rank) // rpc_num_workers
            val_end_idx = (total_val_samples * (rpc_worker_rank + 1)) // rpc_num_workers

            val_indices = list(range(val_start_idx, val_end_idx))

            val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)
        else:
            # Single worker: full validation set
            val_dataset = full_val_dataset
            print(f"📊 SINGLE WORKER - Using full datasets:")
            print(f"   Train: {len(train_dataset)} samples")
            print(f"   Val: {len(val_dataset)} samples")
    else:
        raise ValueError(f"Task {config.finetune_task} not supported")
    return train_dataset, val_dataset


def init_finetune_dataloader(config, base_seed, rpc_worker_rank, rpc_num_workers, logger, dataloader_workers=8,
                             rank=-1, world_size=-1):
    """Return ``(train_loader, val_loader)`` for ``config.finetune_task``."""
    train_dataset, val_dataset = build_finetune_datasets(
        config, base_seed, rpc_worker_rank, rpc_num_workers, logger, rank=rank, world_size=world_size
    )
    shuffle_train = config.finetune_task == FinetuneTaskEnum.question_answering
    device = config.device
    device_type = "cuda" if "cuda" in device else "cpu"
    persistent = True if dataloader_workers > 0 else False

    if device_type == "cuda":
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True if shuffle_train else False,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=persistent,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=persistent,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True if shuffle_train else False,
            num_workers=dataloader_workers,
            persistent_workers=persistent,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            shuffle=False,
            num_workers=dataloader_workers,
            persistent_workers=persistent,
        )

    return train_loader, val_loader
