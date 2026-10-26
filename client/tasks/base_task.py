"""The task interface of the client (issue #6, T1.2; finetuning hooks issue #12, P3b).

A task supplies everything that depends on what is trained; the entry point owns the generic loop
(LR schedule, gradient accumulation, clipping, eval and checkpoint cadence), ``global_sync_model`` and
the parameter-server round trip (``client/sync_manager.py``).

The abstract methods are what every task implements. The hooks below them have defaults that are
exactly the pretraining behaviour of the original ``train.py``; a task overrides a hook only where
its training loop differed (the finetuning task keeps the behaviour of the finetuning branch).
"""

from abc import ABC, abstractmethod

from client.utils.utils import print_color
from client.utils.training_utils import configure_optimizers, seed_term
from client.utils.fsdp_utils import (OPTIM_FORMAT_FSDP_FULL, OPTIM_FORMAT_LOCAL, full_optim_state_dict,
                                     load_full_optim_state_dict)


class SyncPayload:
    """What a client sends to the parameter server at a global sync.

    Two kinds, told apart with ``isinstance``:

    * ``Gradients``: a list of tensors (pseudo-gradients). Without ``names`` there is one tensor per
      parameter of ``global_sync_model`` in ``parameters()`` order (pretraining); with ``names`` the
      i-th tensor belongs to the parameter ``names[i]`` (finetuning sends only trainable parameters);
    * ``State``: a dict ``name -> tensor`` (a partial state, e.g. the RAVAN products), sent with the
      state RPCs of the parameter server.

    Both are plain ``list`` / ``dict`` subclasses, so they serialise exactly like the containers they
    replace.
    """

    kind = None


class Gradients(SyncPayload, list):
    """Pseudo-gradients, a ``list`` of tensors; ``names`` (optional) gives the parameter of each."""

    kind = "gradients"

    def __init__(self, iterable=(), names=None):
        super().__init__(iterable)
        self.names = None if names is None else list(names)


class State(SyncPayload, dict):
    """A state, a ``dict`` of name -> tensor."""

    kind = "state"


class BaseTask(ABC):
    """What the generic training loop needs from a task.

    ``measurement`` is the name of the contract-v1 telemetry measurement ("pretraining" | "finetuning"), written
    only with ``VIS_LEGACY_MEASUREMENT=1``; the contract-v2 points go to ``backbone`` with a ``task`` tag.
    """

    measurement: str

    # Switches of the generic loop and the sync manager (defaults: pretraining behaviour)
    log_params_after_sync = True
    """Print the parameter sample (``print_layer_params``) after every global sync."""
    log_sync_summary = False
    """Print ``Synchronized with parameter server. Sent: ..MB, Received: ..MB, New version: v`` after a sync."""
    checkpoint_last_sync_round = False
    """Write the ``--save_on_sync`` checkpoint of the round that reaches ``--max_sync_rounds`` (pretraining
    stops before it)."""

    @abstractmethod
    def build_dataloaders(self, config, rank, world_size, seed):
        """Return ``(train_loader, val_loader)``."""

    @abstractmethod
    def build_model(self, config):
        """Return ``(model, checkpoint or None)``."""

    @abstractmethod
    def fsdp_policy(self, config):
        """Return ``(sharding_strategy, mixed_precision_policy, auto_wrap_policy)`` for FSDP."""

    @abstractmethod
    def trainable_params(self, model):
        """Return the parameters the optimizer step and gradient clipping act on."""

    @abstractmethod
    def forward_and_backward(self, model, batch, config, scale):
        """Forward and backward pass of one micro-batch; return the loss.

        The caller enters ``model.no_sync()`` while accumulating (FSDP). ``scale`` divides the loss
        (gradient accumulation steps); ``None`` means no scaling.
        """

    @abstractmethod
    def evaluate(self, model, val_loader, config):
        """Return ``{"val_loss": ...}`` (a task may add metrics, e.g. ``f1`` / ``exact_match``)."""

    @abstractmethod
    def sync_payload(self, model, global_sync_model):
        """Return the ``SyncPayload`` to send at a global sync (``None`` on non-master ranks)."""

    @abstractmethod
    def apply_sync(self, model, global_sync_model, update):
        """Load the update received from the parameter server into ``model`` and ``global_sync_model``."""

    # ------------------------------------------------------------------ hooks with defaults

    def seed_term(self, cli_seed, *, purpose, restore_from_failure):
        """The run-specific term added to ``RANDOM_SEED * rpc_worker_rank + dist_rank``.

        ``purpose`` is ``"model"`` (``seed_everything``) or ``"data"`` (the dataloader base seed).
        Default: ``seed_term(--seed)`` for both (``--seed`` > ``GDLT_SEED`` > the time).
        """
        return seed_term(cli_seed)

    def on_determinism(self):
        """Called right after deterministic algorithms were enabled (``--deterministic`` /
        ``GDLT_DETERMINISTIC=1``); no-op by default."""
        return None

    def on_initial_model(self, model):
        """Called with the model received from the parameter server (the initial model of workers other
        than 0, or the state restored with --restore_from_failure); returns the model to train.
        Default: unchanged (``place_model`` moves it to the device after the FSDP decision)."""
        return model

    def place_model(self, model, device):
        """Single process (no FSDP): put the model on the training device before the optimizer is built."""
        return model.to(device)

    def describe_model(self, model):
        """Print the model size after the initial model exchange. ``get_num_params`` excludes the position
        embedding for GPT-2 (nanoGPT) and counts every parameter for LLaMA (docs/architecture.md)."""
        print_color("number of parameters: %.2fM" % (model.get_num_params() / 1e6,))

    def fsdp_kwargs(self, config):
        """Extra keyword arguments of the ``FSDP(...)`` wrap (e.g. ``use_orig_params``); none by default."""
        return {}

    def build_optimizer(self, model, config, device_type):
        """Return the optimizer (created after the FSDP wrap)."""
        return configure_optimizers(
            model,
            config.weight_decay,
            config.learning_rate,
            (config.beta1, config.beta2),
            device_type,
            print_info=True,
        )

    def optimizer_checkpoint(self, model, optimizer, *, sync):
        """The optimizer entries of a checkpoint (``client/utils/training_utils.make_checkpoint``), called on every rank
        right before a checkpoint is written; ``sync`` is True for a sync checkpoint (written after a synchronised
        iteration). Single process: ``optimizer.state_dict()``. Under FSDP a collective: the full optimizer state
        (``full_optim_state_dict``) on the master process (an empty dict on the other ranks, which write nothing)."""
        if self.dist_training:
            return {"optimizer": full_optim_state_dict(model, optimizer), "optimizer_format": OPTIM_FORMAT_FSDP_FULL}
        return {"optimizer": optimizer.state_dict(), "optimizer_format": OPTIM_FORMAT_LOCAL}

    def restore_optimizer(self, model, optimizer, checkpoint):
        """``init_from: resume``: load the checkpoint's optimizer state into ``optimizer`` (every rank; under FSDP a
        collective that gives every rank its shard of the full state). The start-up checks (``check_resume``) have
        refused a checkpoint whose optimizer state does not fit this run. Returns a description for the log."""
        if self.dist_training:
            load_full_optim_state_dict(model, optimizer, checkpoint["optimizer"])
            return "the full FSDP optimizer state, sharded across the ranks"
        optimizer.load_state_dict(checkpoint["optimizer"])
        return "the optimizer state"

    def log_first_batch(self, batch, logger):
        """Print the first values of the first batch (data-order check); called at iteration 0."""
        X, Y = batch
        # Print the first 5 values of X and Y after flattening for verifying that each worker is training with different data
        print(f"X: {X.flatten()[:5]}")
        print(f"Y: {Y.flatten()[:5]}")
        logger.info(f"X: {X.flatten()[:5]}")
        logger.info(f"Y: {Y.flatten()[:5]}")

    def batch_to_device(self, batch, device, device_type):
        """Move one batch to the training device."""
        X, Y = batch
        if device_type == "cuda":
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
        else:
            X, Y = X.to(device), Y.to(device)
        return X, Y

    def log_step_now(self, iter_num, config):
        """Whether iteration ``iter_num`` prints the step line (and computes the loss for telemetry)."""
        return (iter_num + 1) % config.log_interval == 0

    def log_eval(self, results, epoch, iter_num, logger):
        """Print task-specific evaluation lines after the ``val loss`` line (master only); none by default."""
        return None

    def on_step(self, iter_num, sync_round):
        """Hook called once per iteration after the step bookkeeping; no-op by default."""
        return None

    def reset_to_global(self, model, global_sync_model, state):
        """``--ps_reconnect`` (one process per client): load a whole global model state into the model and into
        ``global_sync_model``; the local training since the last sync is discarded. Default: ``load_state_dict``
        into both (the model keeps its device)."""
        model.load_state_dict(state)
        global_sync_model.load_state_dict(state)
