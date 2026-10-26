"""Pretraining task (GPT-2 / LLaMA language modelling on a tokenised ``.bin`` dataset).

Pure extraction from ``client/train.py`` (issue #6, T1.2): the data split, the FSDP wrap policy and the
pseudo-gradient payload (``global_sync_model`` minus the current state). Shared with finetuning: the loss
dispatch and the validation loss (``client/utils/evaluation.py``), the model factory
(``client/utils/training_utils.py``), the dataset and loader builders (``client/utils/data.py``) and the FSDP
helpers (``client/utils/fsdp_utils.py``). Behaviour, prints and log lines are unchanged.
"""

from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from client.model.gpt2 import CausalSelfAttention, MLP
from client.utils.data import build_dataloaders, build_text_datasets
from client.utils.data_shard import client_shard
from client.utils.fsdp_utils import fsdp_policy, full_state_dict, load_state_from_rank0
from client.utils.training_utils import initialize_model
from client.utils.evaluation import estimate_loss, model_loss
from client.tasks.base_task import BaseTask, Gradients


def init_dataloader(config, base_seed, logger, rank, world_size, dataloader_workers=8,
                    rpc_worker_rank=0, rpc_num_workers=1):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    # Training shard (client/utils/data_shard.py): none = the FSDP rank of this client (torchrun RANK /
    # WORLD_SIZE, -1 without torchrun: the whole file); client = the global shard across clients and ranks.
    # Validation: the FSDP rank of this client.
    if config.data_shard == "client":
        train_shard = client_shard(rpc_worker_rank, rpc_num_workers, rank, world_size)
    else:
        train_shard = (rank, world_size)
    train_dataset, val_dataset = build_text_datasets(
        config, logger, base_seed, train_shard=train_shard, val_shard=(rank, world_size))
    return build_dataloaders(config, train_dataset, val_dataset, dataloader_workers=dataloader_workers)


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
        return initialize_model(config.init_from, config.model, crop_to_config=True, out_dir=config.out_dir)

    def fsdp_policy(self, config):
        # wrapping policy: the attention and MLP blocks of the nanoGPT-style GPT-2 (TODO: CPU offloading)
        return fsdp_policy(config, ModuleWrapPolicy({CausalSelfAttention, MLP}))

    def trainable_params(self, model):
        return model.parameters()

    def forward_and_backward(self, model, batch, config, scale):
        # Same dispatch with and without torchrun (before P2 the single-process path made the GPT-2 call for
        # every model, which gives no loss for LLaMA)
        loss, _ = model_loss(model, batch, config)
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
            cpu_state = full_state_dict(model)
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
            # Master process: provides the updated parameters; non-master processes: an empty state dict,
            # DCP distributes the parameters
            results = load_state_from_rank0(model, updated_params, master_process=self.master_process)
            if self.master_process:
                global_sync_model.load_state_dict(updated_params)
            else:
                print(results)
        else:
            model.load_state_dict(updated_params)
            model.to(self.device)
            global_sync_model.load_state_dict(updated_params)

    def reset_to_global(self, model, global_sync_model, state):
        """``--ps_reconnect``: the update of a round (the whole state; ``sync_payload`` may have left the model on
        the CPU)."""
        self.apply_sync(model, global_sync_model, state)
