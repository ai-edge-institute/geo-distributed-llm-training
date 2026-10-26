"""Start-up checks of the client: what can be refused before the client joins the parameter server.

A failed check raises ``StartupError``, whose message is one line naming the argument or file and what to do;
``client/main.py`` prints it and exits with code 1, without a traceback.

``check_startup`` (issue #61) runs before any RPC and before torch.distributed is initialised: argument ranges and
combinations (rank within the client count, compression with low precision or finetuning, --ps_reconnect), the
documented refusals (hybrid LoRA and RAVAN on LLaMA under torchrun, resume for question answering and LLaMA
finetuning), the batch sizes, the device (a visible card for ``device: cuda`` and for every torchrun process), the
prepared data files and their size, the Hugging Face model in the cache when the hub is offline, and the InfluxDB
settings of ``--enable_stats_upload``.

``check_resume`` (``init_from: resume``, issue #56) reads ``<out_dir>/ckpt.pt`` memory-mapped (the tensors are not
read) and refuses a checkpoint this run cannot continue: one written with another data stream (dataset,
``data_shard``, training shard, torchrun world size) or whose optimizer state is not in the form this run needs (a
full FSDP state under torchrun, one process's state otherwise).
"""
import os

from client.utils.config import (ConfigError, AdaptationEnum, FinetuneTaskEnum, HF_MODEL_IDS, InitFromEnum,
                                 TaskTypeEnum, is_llama)
from client.utils.data_shard import training_shard
from client.utils.fsdp_utils import OPTIM_FORMAT_FSDP_FULL, OPTIM_FORMAT_LOCAL


class StartupError(ConfigError):
    """A configuration or environment error found at start-up; the message is one line for the user."""


def _cvd():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return "unset" if value is None else (value or '""')


def adaptation_method(config):
    """The adaptation of a finetuning run as the task resolves it (YAML, else ADAPTATION_METHOD, else lora)."""
    if config.adaptation is not None:
        return config.adaptation.method.value
    return (os.getenv("ADAPTATION_METHOD") or "lora").lower()


def _offline():
    return any(os.getenv(v, "").strip().lower() in ("1", "true", "yes", "on")
               for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def hf_model_needed(config):
    """The Hugging Face id (or local directory) whose files the run reads, or None (a GPT-2 from scratch or from a
    checkpoint). LLaMA from scratch or resumed reads the architecture (config.json) of its id."""
    if config.task_type == TaskTypeEnum.pretrain:
        if config.init_from == InitFromEnum.hf:
            return "gpt2" if not is_llama(config) else HF_MODEL_IDS[config.model.name]
        return HF_MODEL_IDS[config.model.name] if is_llama(config) else None
    hf_id = config.hf_model_id or HF_MODEL_IDS[config.model.name]
    if config.finetune_task == FinetuneTaskEnum.question_answering:
        return hf_id
    if config.init_from == InitFromEnum.hf:
        return "gpt2" if not is_llama(config) else hf_id
    return hf_id if is_llama(config) else None


def check_hf_cache(model_id):
    """``StartupError`` when the hub is offline (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE) and ``model_id`` (an id or a
    local directory) has no config.json in the cache; online, the files are downloaded when the model is built."""
    if os.path.isdir(model_id):
        if not os.path.isfile(os.path.join(model_id, "config.json")):
            raise StartupError(f"hf_model_id {model_id}: a directory without config.json (a Hugging Face snapshot "
                               f"directory is expected)")
        return
    if not _offline():
        return
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return
    found = try_to_load_from_cache(model_id, "config.json")
    if not isinstance(found, str):
        cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        raise StartupError(f"Hugging Face model {model_id!r} is not in the cache {cache} and the hub is offline "
                           f"(HF_HUB_OFFLINE=1): download it once with network access (huggingface-cli download "
                           f"{model_id}), point HF_HOME at a cache that has it, or set hf_model_id to a local snapshot "
                           f"directory")


def check_data(config, *, rpc_worker_rank, rpc_num_workers, rank, world_size):
    """The prepared files of ``config.dataset`` exist (relative to the current directory) and every shard of the
    training and validation data holds at least one window."""
    import numpy as np
    data_dir = os.path.join("client", "data", config.dataset)
    qa = config.task_type == TaskTypeEnum.finetune and config.finetune_task == FinetuneTaskEnum.question_answering
    names = ([f"train_{config.model.name.value}.bin", f"val_{config.model.name.value}.bin"] if qa
             else ["train.bin", "val.bin"])
    for name in names:
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            prepare = os.path.join(data_dir, "prepare.py")
            how = (f"run `python {prepare}` first" if os.path.isfile(prepare)
                   else "prepare the dataset first (docs/usage.md)")
            raise StartupError(f"dataset {config.dataset}: {path} not found (relative to {os.getcwd()}): {how}")
    if qa:
        return
    itemsize = np.dtype(np.uint32 if is_llama(config) else np.uint16).itemsize
    block = config.model.block_size
    task = config.task_type.value
    train = training_shard(task, config.data_shard, rpc_worker_rank, rpc_num_workers, rank, world_size)
    val = (rpc_worker_rank, rpc_num_workers) if task == "finetune" else training_shard(
        "pretrain", "none", rpc_worker_rank, rpc_num_workers, rank, world_size)
    for name, (shard, shards) in zip(names, (train, val)):
        tokens = os.path.getsize(os.path.join(data_dir, name)) // itemsize
        if (tokens - block) // shards < 1:
            raise StartupError(f"dataset {config.dataset}: {name} holds {tokens} tokens, too few for windows of "
                               f"block_size {block} split into {shards} shards (shard {shard})")


def check_startup(args, config, *, dist_training, world_size, local_rank):
    """The start-up checks of ``main.py`` (see the module docstring), before anything is loaded or contacted."""
    yaml = args.config
    if not 0 <= args.rpc_worker_rank < args.rpc_num_workers:
        raise StartupError(f"--rpc_worker_rank {args.rpc_worker_rank}: must be in [0, --rpc_num_workers "
                           f"{args.rpc_num_workers})")
    if not config.eval_only and not args.rpc_master_addr:
        raise StartupError("--rpc_master_addr: required (the address of the parameter server; only an eval_only run "
                           "goes without)")
    if args.use_low_precision and args.payload_compression != "off":
        raise StartupError(f"--payload_compression {args.payload_compression} quantises float32 payloads; it cannot be "
                           f"combined with --use_low_precision")
    finetune = config.task_type == TaskTypeEnum.finetune
    method = adaptation_method(config) if finetune else None
    if finetune and args.payload_compression != "off":
        raise StartupError("--payload_compression is not supported for task_type finetune (v1: named gradients and "
                           "RAVAN states are sent uncompressed)")
    if args.ps_reconnect > 0 and dist_training:
        raise StartupError("--ps_reconnect: not supported under torchrun (FSDP) yet; run the client as one process, "
                           "or without --ps_reconnect")
    if args.ps_reconnect > 0 and method == "ravan":
        raise StartupError("--ps_reconnect: not supported with adaptation ravan (the RAVAN state of the parameter "
                           "server is not part of the model it keeps, so a restarted one could not be re-bootstrapped)")
    # the documented refusals (docs/finetuning.md), before anything is uploaded
    if finetune and dist_training and method == AdaptationEnum.hybrid_lora.value:
        raise StartupError("adaptation hybrid_lora: not supported under torchrun (FSDP): it toggles requires_grad "
                           "between parameter groups, which has not been validated with FSDP; run one process per "
                           "client")
    if finetune and dist_training and method == AdaptationEnum.ravan.value and is_llama(config):
        raise StartupError(f"adaptation ravan with {config.model.name.value} under torchrun (FSDP): deferred (torch 2.5 "
                           f"FSDP with use_orig_params and bf16 fails after the first optimizer step, docs/finetuning.md); "
                           f"run RAVAN on LLaMA as one process per client, or use lora")
    if finetune and config.init_from == InitFromEnum.resume and (
            config.finetune_task == FinetuneTaskEnum.question_answering or is_llama(config)):
        what = "question answering" if config.finetune_task == FinetuneTaskEnum.question_answering else "LLaMA finetuning"
        raise StartupError(f"init_from: resume is not supported for {what} (use init_from: hf)")
    if finetune and config.finetune_task == FinetuneTaskEnum.question_answering and config.init_from not in (
            InitFromEnum.hf, InitFromEnum.scratch):
        raise StartupError(f"init_from {config.init_from.value}: not supported for question answering (use hf)")
    if finetune and config.finetune_task == FinetuneTaskEnum.question_answering and is_llama(config) \
            and config.init_from == InitFromEnum.scratch:
        raise StartupError("init_from scratch: not supported for LLaMA question answering (use hf)")
    if config.equivalent_batch_size % (config.batch_size * world_size) != 0:
        raise StartupError(f"{yaml}: equivalent_batch_size {config.equivalent_batch_size} must be a multiple of "
                           f"batch_size {config.batch_size} x torchrun world size {world_size}")
    # the device: a visible card for device cuda and for every torchrun process
    import torch
    if dist_training:
        visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if local_rank >= visible:
            raise StartupError(f"torchrun process LOCAL_RANK {local_rank}: {visible} card(s) visible "
                               f"(CUDA_VISIBLE_DEVICES={_cvd()}); FSDP needs one card per process: --nproc_per_node "
                               f"at most the visible cards")
    elif config.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise StartupError(f"device: {config.device} ({yaml}), but no GPU is visible (CUDA_VISIBLE_DEVICES="
                               f"{_cvd()}): set `device: cpu` in the YAML, or make a card visible")
        index = int(config.device.split(":")[1]) if ":" in config.device else 0
        if index >= torch.cuda.device_count():
            raise StartupError(f"device: {config.device} ({yaml}): {torch.cuda.device_count()} card(s) visible "
                               f"(CUDA_VISIBLE_DEVICES={_cvd()})")
    check_data(config, rpc_worker_rank=args.rpc_worker_rank, rpc_num_workers=args.rpc_num_workers,
               rank=int(os.environ.get("RANK", -1)), world_size=int(os.environ.get("WORLD_SIZE", -1)))
    model_id = hf_model_needed(config)
    if model_id:
        check_hf_cache(model_id)
    if args.enable_stats_upload:
        from client.utils.telemetry import INFLUX_KEYS, influx_settings
        values, _ = influx_settings()
        missing = [f"GDLT_INFLUX_{k}" for k in INFLUX_KEYS if not values[k]]
        if missing:
            raise StartupError(f"--enable_stats_upload needs the InfluxDB settings GDLT_INFLUX_URL, GDLT_INFLUX_ORG, "
                               f"GDLT_INFLUX_TOKEN and GDLT_INFLUX_BUCKET (or the older VIS_INFLUX_*) in the "
                               f"environment: {', '.join(missing)} missing (docs/telemetry.md); or run without "
                               f"--enable_stats_upload")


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
