"""The task interface of the client (issue #6, T1.2).

A task supplies everything that depends on what is trained; the entry point owns the generic loop
(LR schedule, gradient accumulation, clipping, eval and checkpoint cadence), ``global_sync_model`` and
the parameter-server round trip (``client/sync_manager.py``).
"""

from abc import ABC, abstractmethod


class SyncPayload:
    """What a client sends to the parameter server at a global sync.

    Two kinds, told apart with ``isinstance``:

    * ``Gradients``: a list of tensors, one per parameter of ``global_sync_model`` in
      ``parameters()`` order (the pseudo-gradient of pretraining);
    * ``State``: a dict ``name -> tensor`` (a partial or full state, e.g. adapters for finetuning).

    Both are plain ``list`` / ``dict`` subclasses, so they serialise exactly like the containers they
    replace.
    """

    kind = None


class Gradients(SyncPayload, list):
    """Pseudo-gradients, a ``list`` of tensors."""

    kind = "gradients"


class State(SyncPayload, dict):
    """A state, a ``dict`` of name -> tensor."""

    kind = "state"


class BaseTask(ABC):
    """What the generic training loop needs from a task.

    ``measurement`` is the telemetry measurement name ("pretraining" | "finetuning").
    """

    measurement: str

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
        """Return ``{"val_loss": ...}``."""

    @abstractmethod
    def sync_payload(self, model, global_sync_model):
        """Return the ``SyncPayload`` to send at a global sync (``None`` on non-master ranks)."""

    @abstractmethod
    def apply_sync(self, model, global_sync_model, update):
        """Load the update received from the parameter server into ``model`` and ``global_sync_model``."""

    def on_step(self, iter_num, sync_round):
        """Hook called once per iteration after the step bookkeeping; no-op by default."""
        return None
