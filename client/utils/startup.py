"""Start-up checks of the client: what can be refused before the client joins the parameter server.

A failed check raises ``StartupError``, whose message is one line naming the argument or file and what to do;
``client/main.py`` prints it and exits with code 1, without a traceback.

``check_resume`` (``init_from: resume``, issue #56) reads ``<out_dir>/ckpt.pt`` memory-mapped (the tensors are not
read) and refuses a checkpoint this run cannot continue: one written with another data stream (dataset,
``data_shard``, training shard, torchrun world size) or whose optimizer state is not in the form this run needs (a
full FSDP state under torchrun, one process's state otherwise).
"""
import os

from client.utils.data_shard import training_shard
from client.utils.fsdp_utils import OPTIM_FORMAT_FSDP_FULL, OPTIM_FORMAT_LOCAL


class StartupError(Exception):
    """A configuration or environment error found at start-up; the message is one line for the user."""


def data_record(config, *, rpc_worker_rank, rpc_num_workers, world_size):
    """The ``data`` entry of a checkpoint: what fixes the training data stream of the run (``world_size`` 1 for a
    single process); ``train_shard`` is the shard of FSDP rank 0, the process that writes the checkpoint."""
    return {
        "dataset": config.dataset,
        "data_shard": config.data_shard,
        "task_type": config.task_type.value,
        "rpc_worker_rank": int(rpc_worker_rank),
        "rpc_num_workers": int(rpc_num_workers),
        "world_size": int(world_size),
        "train_shard": list(training_shard(config.task_type.value, config.data_shard, rpc_worker_rank,
                                           rpc_num_workers, 0, world_size)),
    }


def check_resume(config, *, rpc_worker_rank, rpc_num_workers, world_size, say=print):
    """``init_from: resume``: the checks of ``<out_dir>/ckpt.pt`` against this run (``world_size`` 1 without
    torchrun). Returns the checkpoint's ``(resume_iter, sync)``; ``say`` gets the notes (an older checkpoint whose data
    stream cannot be checked)."""
    from client.utils.training_utils import load_checkpoint, resume_checkpoint_path
    try:
        path = resume_checkpoint_path(config.out_dir)
    except FileNotFoundError as e:
        raise StartupError(str(e)) from None
    try:
        checkpoint = load_checkpoint(path, mmap=True)
    except (ValueError, RuntimeError, OSError) as e:
        raise StartupError(f"init_from: resume: cannot read {path}: {e}") from None
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "iter_num" not in checkpoint:
        raise StartupError(f"init_from: resume: {path} is not a checkpoint of this client (no model / iter_num)")

    now = data_record(config, rpc_worker_rank=rpc_worker_rank, rpc_num_workers=rpc_num_workers,
                      world_size=world_size)
    then = checkpoint.get("data")
    fmt = checkpoint.get("optimizer_format")
    if then is None:
        say(f"init_from: resume: {path} was written before checkpoints recorded their data stream: the dataset, "
            f"data_shard and shard of this run are not checked against it")
    else:
        checks = [("dataset", "dataset"), ("data_shard", "data_shard"),
                  ("world_size", "torchrun world size (--nproc_per_node; 1 without torchrun)"),
                  ("train_shard", "training shard (data_shard, --rpc_worker_rank, --rpc_num_workers, world size)")]
        for key, what in checks:
            if then.get(key) is not None and then.get(key) != now[key]:
                was, is_ = then.get(key), now[key]
                if key == "train_shard":
                    was, is_ = f"{was[0]}/{was[1]}", f"{is_[0]}/{is_[1]}"
                workers = (f" (--rpc_num_workers {then.get('rpc_num_workers')} then, {rpc_num_workers} now)"
                           if key == "train_shard" else "")
                raise StartupError(
                    f"init_from: resume: {path} was written with {what} {was}, this run has {is_}{workers}; a resumed "
                    f"run continues the data stream of the run it resumes: start it with the same settings")
    if world_size > 1 and fmt != OPTIM_FORMAT_FSDP_FULL:
        raise StartupError(
            f"init_from: resume under torchrun: {path} does not hold the full FSDP optimizer state (written by "
            f"{'a single process' if fmt == OPTIM_FORMAT_LOCAL else 'a version before checkpoint format 2, which saved FSDP rank 0 shard only'}): "
            f"it cannot be resumed under torchrun")
    if world_size <= 1 and fmt == OPTIM_FORMAT_FSDP_FULL:
        raise StartupError(f"init_from: resume: {path} was written under torchrun (full FSDP optimizer state); "
                           f"resume it under torchrun with the same --nproc_per_node")
    resume_iter = int(checkpoint.get("resume_iter", checkpoint["iter_num"]))
    sync = bool(checkpoint.get("sync", False))
    del checkpoint
    return resume_iter, sync
