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
* question answering: ``client/data/<dataset>/{train,val}_<model>.bin`` written by ``client/data/squad/prepare.py``
  (a dict of tensors, format ``gdlt-squad-tensors-1``, read with ``torch.load(weights_only=True)``; every example is
  the dict of int64 tensors the Hugging Face dataset gave), contiguous per-worker slices, the training loader
  shuffled (``shuffle=True``: the sampler draws from the global torch generator);
* 8 loader workers with persistent workers on CUDA. On the CPU the loaders keep the workers (the branch
  passed ``persistent_workers=True`` with no workers, which the DataLoader refuses).
"""

import os
import pickle

import torch

from client.utils.config import FinetuneTaskEnum
from client.utils.data import build_dataloaders, build_text_datasets
from client.utils.data_shard import client_shard, log_shard


SQUAD_FORMAT = "gdlt-squad-tensors-1"   # written by client/data/squad/prepare.py
SQUAD_KEYS = ("input_ids", "attention_mask", "start_positions", "end_positions")


class QATensorDataset(torch.utils.data.Dataset):
    """A tokenised question-answering split of ``client/data/squad/prepare.py``: example ``i`` is
    ``{key: tensor[i] as int64}`` for the four keys (what the Hugging Face dataset with the torch format gave)."""

    def __init__(self, data, path):
        sizes = {k: int(data[k].shape[0]) for k in SQUAD_KEYS}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"{path}: the tensors hold different numbers of examples {sizes}")
        self.tensors = {k: data[k] for k in SQUAD_KEYS}
        self.size = sizes["input_ids"]

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {k: v[index].long() for k, v in self.tensors.items()}


def load_qa_split(path):
    """The ``QATensorDataset`` of one prepared split (``torch.load(weights_only=True)``); a file of an older
    ``prepare.py`` (a pickled ``datasets.Dataset``) is refused with what to do."""
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        raise ValueError(f"{path} was written by an older client/data/squad/prepare.py (a pickled datasets.Dataset "
                         f"that points into the local datasets cache): run `python client/data/squad/prepare.py` "
                         f"again") from None
    if not isinstance(data, dict) or data.get("format") != SQUAD_FORMAT or any(
            not torch.is_tensor(data.get(k)) for k in SQUAD_KEYS):
        raise ValueError(f"{path} is not a prepared question-answering split ({SQUAD_FORMAT}): run "
                         f"`python client/data/squad/prepare.py`")
    return QATensorDataset(data, path)


def build_finetune_datasets(config, base_seed, rpc_worker_rank, rpc_num_workers, logger, rank=-1, world_size=-1):
    """Return ``(train_dataset, val_dataset)`` for ``config.finetune_task``; ``rank``/``world_size`` are the
    torchrun ones (-1 without torchrun), used only by ``data_shard: client``."""
    if config.data_shard == "client":
        train_rank, train_world = client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size)
    else:
        train_rank, train_world = rpc_worker_rank, rpc_num_workers
    if config.finetune_task == FinetuneTaskEnum.text_generation:
        # validation: the RPC worker's slice
        train_dataset, val_dataset = build_text_datasets(
            config, logger, base_seed, train_shard=(train_rank, train_world),
            val_shard=(rpc_worker_rank, rpc_num_workers))
    elif config.finetune_task == FinetuneTaskEnum.question_answering:
        data_dir = os.path.join("client/data", config.dataset)
        model_name = config.model.name.value if hasattr(config.model.name, "value") else str(config.model.name)
        train_file_path = os.path.join(data_dir, f"train_{model_name}.bin")
        val_file_path = os.path.join(data_dir, f"val_{model_name}.bin")

        # Load full datasets
        full_train_dataset = load_qa_split(train_file_path)
        full_val_dataset = load_qa_split(val_file_path)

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
    # the QA training loader shuffles (a map-style dataset); the text windows are shuffled by the dataset
    shuffle_train = config.finetune_task == FinetuneTaskEnum.question_answering
    return build_dataloaders(config, train_dataset, val_dataset, dataloader_workers=dataloader_workers,
                             shuffle_train=shuffle_train)
