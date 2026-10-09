"""Training tasks: what a client trains (data, model, loss, evaluation, sync payload).

The generic loop in the client entry point calls a task through the ``BaseTask`` interface.
"""

from client.tasks.base_task import BaseTask, SyncPayload, Gradients, State

__all__ = ["BaseTask", "SyncPayload", "Gradients", "State"]
