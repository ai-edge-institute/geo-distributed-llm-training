"""Pretraining task (GPT-2 / LLaMA language modelling on a tokenised ``.bin`` dataset).

Pure extraction from ``client/train.py`` (issue #6, T1.2): ``init_dataloader``, ``set_fsdp_config``,
``estimate_loss``, the GPT-2 / LLaMA loss branch and the pseudo-gradient payload
(``global_sync_model`` minus the current state). Behaviour, prints and log lines are unchanged.
"""

import os
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.cuda.nccl as nccl

# FSDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import (
    ModuleWrapPolicy,
)

# Import distributed checkpoint utilities
import torch.distributed.checkpoint.state_dict as dcp_state_dict

from client.model.gpt2 import CausalSelfAttention, MLP
from client.utils.IterableTextDataset import IterableTextDataset
from client.utils.config import ModelTypeEnum
from client.utils.data_shard import client_shard, log_shard
from client.utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies
from client.utils.training_utils import initialize_model
from client.utils.utils import print_color
from client.tasks.base_task import BaseTask, Gradients


def init_dataloader(config, base_seed, logger, rank, world_size, dataloader_workers=8,
                    rpc_worker_rank=0, rpc_num_workers=1):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    data_dir = os.path.join("client/data", config.dataset)
    train_file_path = os.path.join(data_dir, "train.bin")
    val_file_path = os.path.join(data_dir, "val.bin")

    # Training shard (client/utils/data_shard.py): none = the FSDP rank of this client (torchrun RANK /
    # WORLD_SIZE, -1 without torchrun: the whole file); client = the global shard across clients and ranks
    if config.data_shard == "client":
        train_rank, train_world = client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size)
    else:
        train_rank, train_world = rank, world_size
    # Create datasets
    train_dataset = IterableTextDataset(
        train_file_path,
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
        val_file_path,
        config.model.block_size,
        "val",
        logger=logger,
        rank=rank,
        world_size=world_size,
        model_name=config.model.name,
    )

    # Create data loaders
    device = config.device
    device_type = "cuda" if "cuda" in device else "cpu"
    if device_type == "cuda":
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            pin_memory=True,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
    else:
        # Same loaders as on CUDA (worker count, so the same data order; eval batch size) without
        # pinned memory. persistent_workers only when there are workers.
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.eval_batch_size,
            num_workers=dataloader_workers,
            persistent_workers=True if dataloader_workers > 0 else False,
        )

    return train_loader, val_loader


def set_fsdp_config(config):
    # FSDP configuration

    if config.sharding_strategy == "full_shard":
        model_sharding_strategy = ShardingStrategy.FULL_SHARD
    elif config.sharding_strategy == "no_shard":
        model_sharding_strategy = ShardingStrategy.NO_SHARD
    else:
        raise ValueError("Unknown sharding strategy")

    mp_policy = None
    warpping_policy = None

    bf16_ready = bfloat_support()
    if bf16_ready:
        print_color(
            f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP",
            "yellow",
        )
    else:
        print(
            f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), falling back to float32 computation",
            "yellow",
        )
    if bf16_ready:
        # mixed precision training with FSDP
        mp_policy = MixedPrecisionPolicies.bfSixteen
    else:
        # XXX: can be unstable as we calc with fp32 but update with fp16
        mp_policy = MixedPrecisionPolicies.bfSixteen_working

    # wrapping policy
    # TODO: CPU offloading
    wrapping_policy = ModuleWrapPolicy({CausalSelfAttention, MLP})

    return model_sharding_strategy, mp_policy, wrapping_policy


@torch.no_grad()
def estimate_loss(model, eval_iters, config, val_dataloader, dist_training):
    model.eval()

    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters

    device_type = "cuda" if "cuda" in config.device else "cpu"
    losses = torch.zeros(3).to(config.device)

    if dist_training:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        rank = int(os.environ.get("RANK", -1))
        world_size = int(os.environ.get("WORLD_SIZE", -1))

        assert (
            local_rank != -1 and rank != -1 and world_size != -1
        ), "Rank information not found"

        if rank == 0:
            inner_pbar = tqdm(
                range(eval_iters), colour="green", desc="Validation Epoch"
            )

        with torch.no_grad():
            for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert (
                    device_type == "cuda"
                ), "Distributed training should be done on GPU"
                # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                X, Y = X.to(config.device, non_blocking=True), Y.to(
                    config.device, non_blocking=True
                )

                if config.model.name == ModelTypeEnum.llama_1b or config.model.name == ModelTypeEnum.llama_8b:
                    # For Hugging Face's CausalLM, clone the input IDs to labels as the model internally handles the shift by one operation.
                    Y = X.clone()
                    output = model(input_ids=X, labels=Y)
                    loss = output.loss
                elif config.model.name == ModelTypeEnum.gpt2:
                    logits, loss = model(X, Y)
                else:
                    raise ValueError(f"Unknown model type: {config.model.name}")

                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps

                if rank == 0:
                    inner_pbar.update(1)

        dist.all_reduce(
            losses, op=dist.ReduceOp.SUM
        )  # use all_reduce to sum the losses across all processes
        val_loss = losses[0] / losses[1]
        if rank == 0:
            inner_pbar.close()
            print(f"Validation Loss: {val_loss:.4f}")
    else:
        inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")
        with torch.no_grad():
            for batch_idx, (X, Y) in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break

                if device_type == "cuda":
                    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
                    X, Y = X.to(config.device, non_blocking=True), Y.to(
                        config.device, non_blocking=True
                    )
                else:
                    X, Y = X.to(config.device), Y.to(config.device)

                if config.model.name == ModelTypeEnum.llama_1b or config.model.name == ModelTypeEnum.llama_8b:
                    # For Hugging Face's CausalLM, clone the input IDs to labels as the model internally handles the shift by one operation.
                    Y = X.clone()
                    output = model(input_ids=X, labels=Y)
                    loss = output.loss
                elif config.model.name == ModelTypeEnum.gpt2:
                    logits, loss = model(X, Y)
                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps

                inner_pbar.update(1)

        val_loss = losses[0] / losses[1]
        inner_pbar.close()
        print(f"Validation Loss: {val_loss:.4f}")

    model.train()

    return val_loss


class PretrainTask(BaseTask):
    """Next-token pretraining of GPT-2 / LLaMA; syncs pseudo-gradients with the parameter server.

    ``dist_training``, ``master_process`` and ``device`` come from the entry point's distributed set-up;
    ``logger`` is the trainer's log (the datasets log their shuffling to it).
    """

    measurement = "pretraining"

    def __init__(self, *, logger, dist_training, master_process, device, rpc_worker_rank=0, rpc_num_workers=1):
        self.logger = logger
        self.dist_training = dist_training
        self.master_process = master_process
        self.device = device
        self.rpc_worker_rank = rpc_worker_rank   # global shard of data_shard: client
        self.rpc_num_workers = rpc_num_workers

    def build_dataloaders(self, config, rank, world_size, seed):
        return init_dataloader(config, seed, self.logger, rank, world_size,
                               rpc_worker_rank=self.rpc_worker_rank, rpc_num_workers=self.rpc_num_workers)

    def build_model(self, config):
        return initialize_model(config.init_from, config.model, out_dir=config.out_dir)

    def fsdp_policy(self, config):
        return set_fsdp_config(config)

    def trainable_params(self, model):
        return model.parameters()

    def forward_and_backward(self, model, batch, config, scale):
        X, Y = batch
        # Same dispatch with and without torchrun (before P2 the single-process path made the GPT-2 call for
        # every model, which gives no loss for LLaMA)
        if config.model.name == ModelTypeEnum.gpt2:
            _, loss = model(X, Y)
        elif config.model.name == ModelTypeEnum.llama_1b or config.model.name == ModelTypeEnum.llama_8b:
            # For Hugging Face's CausalLM, clone the input IDs to labels as the model internally handles the shift by one operation.
            Y = X.clone()
            output = model(input_ids=X, labels=Y)
            loss = output.loss
        else:
            raise ValueError(f"Unknown model type: {config.model.name}")
        if scale is not None:
            loss = (
                loss / scale
            )  # scale the loss to account for gradient accumulation
        # normalize the gradient under the hood
        loss.backward()
        return loss

    def evaluate(self, model, val_loader, config):
        val_loss = estimate_loss(
            model, config.eval_iters, config, val_loader, self.dist_training
        )
        return {"val_loss": val_loss}

    def sync_payload(self, model, global_sync_model):
        """Pseudo-gradients ``global_sync_model - current state`` (master only; ``None`` elsewhere).

        Gathers the full state on every rank (an FSDP collective). On a single process the model is
        moved to the CPU; ``apply_sync`` moves it back.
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
        return Gradients(grads)

    def apply_sync(self, model, global_sync_model, update):
        """Load the full state received from the parameter server (``update``, a state dict; ``None``
        on non-master ranks, which receive it through the FSDP broadcast)."""
        updated_params = update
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
