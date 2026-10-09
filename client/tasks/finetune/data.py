"""Finetuning data (issue #12, 3b.2): text generation on a tokenised ``.bin`` corpus and extractive
question answering on a tokenised SQuAD split.

Carried over from ``init_dataloader`` of the finetuning branch's ``client/train.py`` (refactor-phase2
before the merge with main); the data order is unchanged:

* the data is split across the RPC workers (``rpc_worker_rank`` of ``rpc_num_workers``), not across the
  FSDP ranks of one client;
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


def build_finetune_datasets(config, base_seed, rpc_worker_rank, rpc_num_workers, logger):
    """Return ``(train_dataset, val_dataset)`` for ``config.finetune_task``."""
    if config.finetune_task == FinetuneTaskEnum.text_generation:
        data_dir = os.path.join("client/data", config.dataset)
        train_file_path = os.path.join(data_dir, "train.bin")
        val_file_path = os.path.join(data_dir, "val.bin")

        rank = rpc_worker_rank
        world_size = rpc_num_workers

        train_dataset = IterableTextDataset(
            train_file_path,
            config.model.block_size,
            "train",
            logger=logger,
            model_name=config.model.name,
            shuffle=True,
            base_seed=base_seed,
            rank=rank,
            world_size=world_size,
        )
        val_dataset = IterableTextDataset(
            val_file_path,
            config.model.block_size,
            "val",
            logger=logger,
            model_name=config.model.name,
            rank=rank,
            world_size=world_size,
        )
    elif config.finetune_task == FinetuneTaskEnum.question_answering:
        data_dir = os.path.join("client/data", config.dataset)
        model_name = config.model.name.value if hasattr(config.model.name, "value") else str(config.model.name)
        train_file_path = os.path.join(data_dir, f"train_{model_name}.bin")
        val_file_path = os.path.join(data_dir, f"val_{model_name}.bin")

        # Load full datasets
        full_train_dataset = torch.load(train_file_path, weights_only=False)
        full_val_dataset = torch.load(val_file_path, weights_only=False)

        # Split dataset between workers
        if rpc_num_workers > 1:
            total_train_samples = len(full_train_dataset)
            total_val_samples = len(full_val_dataset)

            train_start_idx = (total_train_samples * rpc_worker_rank) // rpc_num_workers
            train_end_idx = (total_train_samples * (rpc_worker_rank + 1)) // rpc_num_workers

            val_start_idx = (total_val_samples * rpc_worker_rank) // rpc_num_workers
            val_end_idx = (total_val_samples * (rpc_worker_rank + 1)) // rpc_num_workers

            train_indices = list(range(train_start_idx, train_end_idx))
            val_indices = list(range(val_start_idx, val_end_idx))

            train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
            val_dataset = torch.utils.data.Subset(full_val_dataset, val_indices)
        else:
            # Single worker: use full datasets
            train_dataset = full_train_dataset
            val_dataset = full_val_dataset
            print(f"📊 SINGLE WORKER - Using full datasets:")
            print(f"   Train: {len(train_dataset)} samples")
            print(f"   Val: {len(val_dataset)} samples")
    else:
        raise ValueError(f"Task {config.finetune_task} not supported")
    return train_dataset, val_dataset


def init_finetune_dataloader(config, base_seed, rpc_worker_rank, rpc_num_workers, logger, dataloader_workers=8):
    """Return ``(train_loader, val_loader)`` for ``config.finetune_task``."""
    train_dataset, val_dataset = build_finetune_datasets(
        config, base_seed, rpc_worker_rank, rpc_num_workers, logger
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
