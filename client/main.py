import argparse
import os
import sys
import time
import copy
import traceback
from contextlib import nullcontext
import logging
import threading

from client.utils.utils import (
    print_color,
    CheckpointManager,
    LATEST_CHECKPOINT,
)

from client.utils.training_utils import (
    print_layer_params,
    seed_everything,
    configure_determinism,
    make_checkpoint,
)

import torch

# FSDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from client.parameter_client import (ParameterClient, ParameterServerError, JOIN_INITIAL, JOIN_RESTORE,
                                     UPLOAD_INITIAL, DOWNLOAD_LATEST)
from shared.model_payload import initial_model_payload
from client.utils.fsdp_utils import full_state_dict

from client.utils.training_utils import get_lr, setup_distributed_training

from client.utils.config import (TrainingConfig, RANDOM_SEED, TaskTypeEnum, InitFromEnum, ConfigError,
                                 describe_validation_error, resolve_run_paths)
from client.utils.startup import check_resume, check_startup, data_record

from client.utils.telemetry import TelemetryExporter

from client.sync_manager import SyncManager
from client.tasks.base_task import BaseTask
from client.tasks.pretrain_task import PretrainTask

import typing
from typing import Literal, Optional

from pydantic import AliasChoices, Field, ValidationError
from pydantic_settings import BaseSettings

def log_file_name(config: TrainingConfig, kind: str, rpc_worker_rank, dist_rank) -> str:
    """{log_dir}/{model}[-{kind}]-w{rpc_worker_rank}-r{dist_rank}-{YYYYmmdd-HHMMSS}-{pid}.log

    The RPC worker rank, the process rank and the pid keep the files of two clients of one run apart, also when
    they share the run directory and start in the same second (the file is opened with mode "w")."""
    stem = config.model.name if not kind else f"{config.model.name}-{kind}"
    stamp = time.strftime('%Y%m%d-%H%M%S')
    return f"{config.log_dir}/{stem}-w{rpc_worker_rank}-r{dist_rank}-{stamp}-{os.getpid()}.log"

def create_logger(config: TrainingConfig, dist_local_rank, rpc_worker_rank=0):
    logger = logging.getLogger(f"Training Log")
    logger.setLevel(logging.INFO)  # Set to INFO to avoid logging debug-level messages
    file_handler = logging.FileHandler(log_file_name(config, "", rpc_worker_rank, dist_local_rank), mode="w")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

def create_gpu_logger(config: TrainingConfig, dist_local_rank, rpc_worker_rank=0):
    logger = logging.getLogger(f"GPU Utilization Log")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(
        log_file_name(config, "gpu_utilization", rpc_worker_rank, dist_local_rank), mode="w"
    )
    formatter = logging.Formatter("%(asctime)s - GPU Utilization: %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

def log_gpu_utilization(logger, fstats: TelemetryExporter | None, device_index, interval_sec: float = 1.0):
    while True:
        try:
            gpu_utilization = torch.cuda.utilization(device_index)
            logger.info(f"{gpu_utilization}%")
            if fstats is not None:
                fstats.report_gpu_utilization(gpu_utilization)
        except Exception as e:
            logger.info(f"gpu poll error: {e}")
        time.sleep(interval_sec)

def cuda_memory_mb():
    """(reserved, allocated, peak allocated, max reserved) memory of the current CUDA device in MB.

    All zeros when no GPU is visible (`device: cpu` without a card)."""
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0, 0.0
    reserved_memory = torch.cuda.memory_reserved() / 1024**2  # Memory reserved by PyTorch caching allocator
    allocated_memory = torch.cuda.memory_allocated() / 1024**2  # Currently allocated memory
    peak_allocated = torch.cuda.max_memory_allocated() / 1024**2  # Peak allocated memory
    max_reserved = torch.cuda.max_memory_reserved() / 1024**2  # Max reserved memory
    return reserved_memory, allocated_memory, peak_allocated, max_reserved

def create_task(config: TrainingConfig, *, logger, dist_training, master_process, device,
                rpc_worker_rank=0, rpc_num_workers=1) -> BaseTask:
    """Pick the task from the YAML key `task_type` (default `pretrain`)."""
    if config.task_type == TaskTypeEnum.pretrain:
        return PretrainTask(
            logger=logger,
            dist_training=dist_training,
            master_process=master_process,
            device=device,
            rpc_worker_rank=rpc_worker_rank,
            rpc_num_workers=rpc_num_workers,
        )
    if config.task_type == TaskTypeEnum.finetune:
        from client.tasks.finetune import FinetuneTask  # PEFT / transformers only when finetuning
        return FinetuneTask(
            config,
            logger=logger,
            dist_training=dist_training,
            master_process=master_process,
            device=device,
            rpc_worker_rank=rpc_worker_rank,
            rpc_num_workers=rpc_num_workers,
        )
    raise ValueError(f"Unknown task_type: {config.task_type}")

class ProgramArguments(BaseSettings):
    config: str = Field(..., description="Path to the YAML configuration file.")
    rpc_master_addr: Optional[str] = Field(None, description="Address of the RPC master node (the parameter server); required unless the YAML sets eval_only: true.")
    rpc_master_port: int = Field(default=4242, ge=1, le=65535, description="Port of the RPC master node (the parameter server).")
    rpc_num_workers: int = Field(default=1, ge=1, description="Number of workers for training, excluding the parameter server.")
    rpc_worker_rank: int = Field(..., ge=0, description="Global RPC worker rank relative to the rpc parameter server. All FSDP workers share the same rpc worker rank. The rank should be an integer between 0 and num_workers-1.")
    stats_upload_rank: Optional[int] = Field(None, ge=0, description="Client id of the telemetry (tag rank, and client=\"Worker N\" of the v1 measurement) with --enable_stats_upload. Default: --rpc_worker_rank. Set it when several parameter servers number their clients from 0, so that the sites stay apart.")
    restore_from_failure: bool = Field(default=False, description="Attempt to restore the model from the latest state on the parameter server.")
    rpc_timeout: float = Field(1800.0, gt=0, description="Deadline in seconds of the payload calls to the parameter server (uploads, downloads; a sync-mode download waits for the round, default 1800). The join and the acknowledgements have 60 s. A call running longer than 30 s is logged every minute.")
    ps_reconnect: float = Field(0.0, ge=0, description="Seconds to wait for the parameter server when it becomes unreachable or was restarted (default 0 = exit with one line, as before). When on, the client reconnects and joins again: if the parameter server has a model it adopts it (as --restore_from_failure does); if it has none (a fresh process), worker 0 uploads its last global model with its version and the other workers download it. Every client resets its local model to that global model; the local big steps since the last sync are lost (logged), the version numbering continues. Single-process clients only (not under torchrun).")
    use_low_precision: bool = Field(default=False, description="Use low precision (BF16) for gradient and parameter communication.")
    payload_compression: Literal["off", "quant", "quant_huffman"] = Field(default="off", description="Compression of the per-round payloads (gradients out, parameters in); the parameter server must use the same setting. off (default): torch.save payloads; quant: min-max quantisation (--quantization_mode); quant_huffman: quantisation + Huffman coding. Not with --use_low_precision.")
    quantization_mode: Literal["minmax_uint8", "minmax_uint16"] = Field(default="minmax_uint16", description="Quantisation of --payload_compression quant / quant_huffman: minmax_uint8 or minmax_uint16 (default).")
    save_on_sync: bool = Field(default=False, description="Save a checkpoint at every global synchronization.")
    enable_stats_upload: bool = Field(default=False, action="store_true", description="Enable metrics reporting to the visualization server (telemetry contract v2.1, docs/telemetry.md): InfluxDB from GDLT_INFLUX_URL/ORG/TOKEN/BUCKET (fallback VIS_INFLUX_*; refused at start-up when they are missing), run tag = the base run name (--run_name, else the YAML run_name or the config stem; never --run_name_suffix), site tag = GDLT_SITE (default the hostname).")
    sync_mode: Literal["async", "sync"] = Field("async", description="Synchronization cadence. 'async' (default, wall-clock): after every big step the client asks the parameter server (CheckSyncStatus), which says yes once its --sync_seconds have passed (the paper's interval T). 'sync' (step-based): the client syncs every --sync_steps big steps (the paper's local steps H).")
    sync_steps: int = Field(60, ge=1, validation_alias=AliasChoices("sync_steps", "sync_interval"), description="Big steps (optimizer steps) between two synchronizations in 'sync' mode (default 60; the paper's local steps H). Not used in 'async' mode, where the parameter server's --sync_seconds sets the cadence. --sync_interval is the old name of this option and still works.")
    max_sync_rounds: int = Field(-1, ge=-1, description="Maximum number of synchronization rounds before termination (-1 for unlimited)")
    seed: Optional[int] = Field(None, ge=0, description="Fixed seed term: replaces int(time.time()) in the per-process seeds (RANDOM_SEED * rpc_worker_rank + dist_rank + seed) of the model init and the data order. Takes precedence over the GDLT_SEED environment variable. Default: time-based, every run differs.")
    deterministic: bool = Field(default=False, description="Call torch.use_deterministic_algorithms(True, warn_only=True) and set CUBLAS_WORKSPACE_CONFIG=:4096:8 when it is unset. GDLT_DETERMINISTIC=1 in the environment does the same.")
    run_name: Optional[str] = Field(None, description="Run directory name under --runs_root; overrides the YAML run_name and the config-stem default. When set, --run_name_suffix is ignored.")
    run_name_suffix: Optional[str] = Field(None, description="Appended with `_` to the base run name (YAML run_name, else the config stem), e.g. --run_name_suffix smoketest -> shakespear_char_smoketest. Ignored when --run_name is given.")
    runs_root: str = Field("runs", description="Parent directory of all run directories: a bare folder name (relative to the current directory) or an absolute path. Outputs go to {runs_root}/{run_name}/{logs,ckpt/rank<N>,artifacts/rank<N>}.")


def args_from_model(parser: argparse.ArgumentParser, model: ProgramArguments) -> ProgramArguments:
    "Add Pydantic model to an ArgumentParser"
    fields = model.model_fields
    for name, field in fields.items():
        arguments = {
            "dest": name,
            "help": field.description
        }
        if field.annotation is bool:
            arguments["action"] = "store_true"
        if typing.get_origin(field.annotation) is Literal:
            arguments["choices"] = list(typing.get_args(field.annotation))   # argparse names the valid values
        # A field with validation_alias=AliasChoices(...) is offered under every alias, in the order given
        # (--sync_steps and its old name --sync_interval); the value always lands in the field's own name.
        option_names = [name]
        if isinstance(field.validation_alias, AliasChoices):
            option_names = [alias for alias in field.validation_alias.choices if isinstance(alias, str)]
            if name not in option_names:
                option_names.append(name)
            arguments["metavar"] = option_names[0].upper()

        parser.add_argument(*[f"--{option}" for option in option_names], **arguments)

    args = parser.parse_args()
    argument_parser_output = vars(args)
    filtered_arguments = {k: v for k, v in argument_parser_output.items() if v is not None and v != False}
    try:
        return ProgramArguments(**filtered_arguments)
    except ValidationError as e:
        raise ConfigError(describe_validation_error(e, "command line", flags=True, known=fields)) from None

def initialize_config():
    parser = argparse.ArgumentParser(description="Train an LLM.")
    args = args_from_model(parser, ProgramArguments)
    config = TrainingConfig.from_yaml(args.config)
    return args, config

def main():
    args, config = initialize_config()
    # Output locations: {runs_root}/{run_name}/{logs,ckpt/rank<N>,artifacts/rank<N>}
    config = resolve_run_paths(
        config,
        config_path=args.config,
        rpc_worker_rank=args.rpc_worker_rank,
        run_name_override=args.run_name,
        run_name_suffix=args.run_name_suffix,
        runs_root=args.runs_root,
    )

    print_color(config, "yellow")
    print_color(f"Run directory: {config.run_dir}", "yellow")

    dist_training = os.environ.get("RANK", -1) != -1

    # Start-up checks before anything is loaded or contacted (arguments, combinations, device, data, Hugging Face cache,
    # telemetry settings); init_from: resume also checks <out_dir>/ckpt.pt against this run (data stream, optimizer)
    check_startup(args, config, dist_training=dist_training,
                  world_size=int(os.environ.get("WORLD_SIZE", 1)) if dist_training else 1,
                  local_rank=int(os.environ.get("LOCAL_RANK", 0)))
    if config.init_from == InitFromEnum.resume:
        check_resume(config, rpc_worker_rank=args.rpc_worker_rank, rpc_num_workers=args.rpc_num_workers,
                     world_size=int(os.environ.get("WORLD_SIZE", 1)) if dist_training else 1,
                     say=lambda m: print_color(m, "yellow"))

    # Initial distributed training setup
    dist_rank, dist_local_rank, dist_world_size, device, master_process = (
        setup_distributed_training(config, dist_training)
    )
    if dist_training:
        torch.cuda.set_device(dist_local_rank)

    # Create the run directories ({runs_root}/{run_name}/{logs,ckpt/rank<N>,artifacts/rank<N>})
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.out_dir, exist_ok=True)
    os.makedirs(config.artifacts_dir, exist_ok=True)

    # Create loggers
    logger = create_logger(config, dist_local_rank, args.rpc_worker_rank)

    # Task dispatch on config.task_type: PretrainTask or FinetuneTask
    task = create_task(
        config,
        logger=logger,
        dist_training=dist_training,
        master_process=master_process,
        device=device,
        rpc_worker_rank=args.rpc_worker_rank,
        rpc_num_workers=args.rpc_num_workers,
    )

    # Initialize metrics collection
    fstats: TelemetryExporter | None = None
    if args.enable_stats_upload:
        method = getattr(task, "method", None)
        # run tag: the base run name, without --run_name_suffix (which only names the run directory), so
        # that several clients of one run share one dashboard run while keeping their own directories
        run_tag = config.run_name
        if not args.run_name and args.run_name_suffix and run_tag.endswith(f"_{args.run_name_suffix}"):
            run_tag = run_tag[: -len(args.run_name_suffix) - 1]
        fstats = TelemetryExporter(
            measurement=task.measurement,   # v1 measurement, written only with VIS_LEGACY_MEASUREMENT=1
            run=run_tag,
            task=config.task_type.value,
            method=getattr(method, "value", method) or "none",
            rank=args.rpc_worker_rank if args.stats_upload_rank is None else args.stats_upload_rank,
            gpu=dist_local_rank,   # tag of this process' gpu_util points (FSDP ranks share the rank tag)
        )
        fstats.epoch_tot = config.num_epochs
        _ON_FAILURE.append(fstats.close)
    
    # Start GPU utilization logging thread on each process
    if torch.cuda.is_available():
        gpu_logger = create_gpu_logger(config, dist_rank, args.rpc_worker_rank)
        gpu_logging_thread = threading.Thread(
            target=log_gpu_utilization,
            args=(gpu_logger, fstats if args.enable_stats_upload else None, torch.cuda.current_device()),
            daemon=True,
        )
        gpu_logging_thread.start()

    # Join the parameter server (master process) before the data and the model are loaded: an unreachable PS, a
    # wrong rank, a task type or compression that differs from the PS's fail here, in seconds. eval_only: no PS.
    eval_only = config.eval_only
    parameter_client = None
    join = None
    if master_process and not eval_only:
        parameter_client = ParameterClient(
            args.rpc_master_addr,
            args.rpc_master_port,
            use_low_precision=args.use_low_precision,
            payload_compression=args.payload_compression,
            quantization_mode=args.quantization_mode,
            worker_rank=args.rpc_worker_rank,
            rpc_timeout=args.rpc_timeout,
            logger=logger,
        )
        parameter_client.connect()
        method = getattr(task, "method", None)
        join = parameter_client.join(
            JOIN_RESTORE if args.restore_from_failure else JOIN_INITIAL,
            task_type=config.task_type.value,
            adaptation=getattr(method, "value", method) or "",
            num_workers=args.rpc_num_workers,
        )
        logger.info(f"Joined the parameter server {parameter_client.target} as worker {args.rpc_worker_rank}: "
                    f"session {join.session}")

    if args.use_low_precision:
        print_color(
            "Using low precision (BF16) for gradient and parameter communication",
            "yellow",
        )
        logger.info(
            "Using low precision (BF16) for gradient and parameter communication"
        )

    # Model initialization
    seed_everything(
        RANDOM_SEED * args.rpc_worker_rank + dist_rank
        + task.seed_term(args.seed, purpose="model", restore_from_failure=args.restore_from_failure)
    )  # Use different seeds for each worker
    if configure_determinism(args.deterministic):
        logger.info("Deterministic algorithms enabled (CUBLAS_WORKSPACE_CONFIG=%s)", os.environ["CUBLAS_WORKSPACE_CONFIG"])
        task.on_determinism()

    # Initialize DataLoader
    base_seed = (
        RANDOM_SEED * args.rpc_worker_rank + dist_rank
        + task.seed_term(args.seed, purpose="data", restore_from_failure=args.restore_from_failure)
    )

    train_loader, val_loader = task.build_dataloaders(
        config,
        int(os.environ.get("RANK", -1)),
        int(os.environ.get("WORLD_SIZE", -1)),
        base_seed,
    )

    model, checkpoint = task.build_model(config)

    # init_from: resume - the training position stored in <out_dir>/ckpt.pt, read on every rank before
    # --restore_from_failure drops the checkpoint on the master process and before it is released below. A regular
    # checkpoint resumes at its iteration (written at its top, after its evaluation); a sync checkpoint at the next
    # one (written after the synchronised iteration), where the evaluation is not skipped.
    resumed_iter = resumed_best_val_loss = None
    resumed_from_sync = False
    if checkpoint is not None:
        resumed_iter = int(checkpoint.get("resume_iter", checkpoint["iter_num"]))
        resumed_from_sync = bool(checkpoint.get("sync", False))
        resumed_best_val_loss = float(checkpoint["best_val_loss"])

    # Synchronize initial model parameters on the master process
    if master_process and not eval_only:
        if join.action == DOWNLOAD_LATEST:   # --restore_from_failure
            latest_state, model_version, data_size = (
                parameter_client.get_latest_model_state()
            )
            print_color(
                f"Retrieved latest model state (version {model_version}, {data_size:.2f} MB) from parameter server"
            )

            model.load_state_dict(latest_state)
            model = task.on_initial_model(model)
            checkpoint = None  # We don't need to load a checkpoint since we got the state from the parameter server

            print_color("Model successfully restored from parameter server state")
        else:
            # The join decided: only worker 0 talking to PS rank 0 uploads; the initial model travels as a state dict
            # (shared/model_payload.py), never as a pickled module
            if join.action == UPLOAD_INITIAL:
                model_version = 0
                data_size = parameter_client.send_initial_model(
                    initial_model_payload(model, model_version, config.model.model_dump(mode="json")))
                print_color(
                    f"Sent initial model (version {model_version}, {data_size:.2f} MB) to the parameter server for worker {args.rpc_worker_rank}"
                )
            else:
                # Receive the initial model from the parameter server into the model built from this client's YAML
                payload, model_version, data_size = parameter_client.get_initial_model()
                load_initial_state(model, payload)
                model = task.on_initial_model(model)
                print_color(
                    f"Received initial model (version {model_version}, {data_size:.2f} MB) from the parameter server for worker {args.rpc_worker_rank}"
                )

            print_color(
                f"Model initialized and synchronized for worker {args.rpc_worker_rank}"
            )

    # report number of parameters
    task.describe_model(model)

    # Create a cpu model for global synchronization (owned here, passed to the sync manager)
    global_sync_model = None
    if master_process and not eval_only:
        global_sync_model = copy.deepcopy(model).to(
            "cpu"
        )  # model for parameter server synchronization, placed on CPU
        print_layer_params(model, args.rpc_worker_rank, logger)

    # Set up the configuration for FSDP
    # TODO: support more diverse configurations
    # Including:
    # - Sharding Strategy
    # - Mixed Precision Policy
    # - Wrapping Policy
    if dist_training:
        model_sharding_strategy, mp_policy, wrapping_policy = task.fsdp_policy(config)

    # Wrap model into FSDP container if training distributedly
    if dist_training:
        model = FSDP(
            model,
            sharding_strategy=model_sharding_strategy,
            auto_wrap_policy=wrapping_policy,
            mixed_precision=mp_policy,
            device_id=device,
            sync_module_states=True,  # sync module states across workers using parameters on rank 0
            **task.fsdp_kwargs(config),
        )
    else:
        model = task.place_model(model, device)

    if eval_only:
        evaluate_only(task, model, val_loader, config, logger, fstats, master_process,
                      resumed_iter if resumed_iter is not None else 0)
        return

    # Optimizer must be created after the model is wrapped with FSDP
    device_type = "cuda" if "cuda" in device else "cpu"
    local_optimizer = task.build_optimizer(model, config, device_type)
    # init_from: resume: the optimizer state of the checkpoint (not with --restore_from_failure on the master, which
    # took the model from the parameter server and dropped the checkpoint: every rank follows the master)
    restore_optimizer = checkpoint is not None
    if dist_training and config.init_from == InitFromEnum.resume:
        flag = torch.tensor([int(restore_optimizer)], device=device)
        torch.distributed.broadcast(flag, src=0)
        restore_optimizer = bool(flag.item())
    if restore_optimizer:
        how = task.restore_optimizer(model, local_optimizer, checkpoint)
        logger.info(f"Resumed {how} from {os.path.join(config.out_dir, LATEST_CHECKPOINT)}")
    checkpoint = None  # free up memory
    # Retention per kind (best, regular; sync), counted over the files in the directory (earlier runs included)
    checkpoint_manager = CheckpointManager(
        out_dir=config.out_dir, max_checkpoints=config.max_checkpoints, kinds=("best", "regular"), logger=logger
    )  # manage regular checkpoints saving
    sync_checkpoint_manager = CheckpointManager(
        out_dir=config.out_dir, max_checkpoints=config.max_sync_checkpoints, kinds=("sync",), logger=logger
    )  # manage sync checkpoints saving
    # what fixes the training data stream, recorded in every checkpoint and checked by a resume
    data_rec = data_record(config, rpc_worker_rank=args.rpc_worker_rank, rpc_num_workers=args.rpc_num_workers,
                           world_size=dist_world_size)

    # Training loop
    t0 = time.time()
    iter_num = 0
    best_val_loss = 1e9
    if resumed_iter is not None:
        # The checkpoint was written at the top of iteration resumed_iter (after its evaluation, before its
        # forward pass): training continues with that iteration, the LR schedule with it
        iter_num = resumed_iter
        best_val_loss = resumed_best_val_loss
        resumed_msg = (f"Resumed from {os.path.join(config.out_dir, LATEST_CHECKPOINT)}: iteration {iter_num}, "
                       f"best_val_loss {best_val_loss:.4f}")
        if resumed_from_sync:
            resumed_msg += (f" (a sync checkpoint, written after iteration {iter_num - 1} was trained and synchronised: "
                            f"training continues with the next iteration)")
        if master_process:
            print_color(resumed_msg, "yellow")
        logger.info(resumed_msg)
    raw_model = (
        model.module if dist_training else model
    )  # unwrap FSDP wrapper if needed

    # Calculate the gradient accumulation steps
    assert (
        config.equivalent_batch_size % (config.batch_size * dist_world_size) == 0
    ), "Equivalent batch size must be divisible by the product of batch size and world size"
    config.gradient_accumulation_steps = config.equivalent_batch_size // (
        config.batch_size * dist_world_size
    )
    if master_process:
        print_color(
            f"Gradient accumulation steps: {config.gradient_accumulation_steps}",
            "red",
        )
        logger.info(
            f"Gradient accumulation steps: {config.gradient_accumulation_steps}"
        )

    # A regular checkpoint is written at the top of its iteration. When that iteration is not the first micro-step of a
    # gradient-accumulation cycle, the gradients of the cycle's earlier micro-steps are not in the checkpoint (the
    # weights are, unchanged since the cycle began): training restarts at the cycle's first micro-step and accumulates
    # them again on the same batches. Evaluations and checkpoints up to the resumed iteration are not repeated.
    no_eval_until = -1
    if resumed_iter is not None and not resumed_from_sync:
        no_eval_until = resumed_iter
        cycle_start = resumed_iter - resumed_iter % config.gradient_accumulation_steps
        if cycle_start != resumed_iter:
            iter_num = cycle_start
            restart_msg = (f"Resumed inside a gradient-accumulation cycle: training restarts at iteration {iter_num} "
                           f"to accumulate the gradients of iterations {iter_num}-{resumed_iter - 1} again")
            if master_process:
                print_color(restart_msg, "yellow")
            logger.info(restart_msg)

    if args.save_on_sync and resumed_iter is not None:
        # every rank takes this branch (resumed_iter is set on every rank): under FSDP the version-0 sync checkpoint
        # below is a collective, which the other ranks must not enter while the master skips it
        if master_process:
            logger.info("Resumed run: no sync checkpoint of the initial model (the resumed run wrote it)")
    elif args.save_on_sync:
        # We save the beginning model state before starting training (the optimizer entries: a collective under FSDP)
        optimizer_entries = task.optimizer_checkpoint(model, local_optimizer, sync=True)
        if master_process:
            checkpoint = make_checkpoint(global_sync_model.state_dict(), optimizer_entries, config, 0, 1e9, sync=True,
                                         resume_iter=0, data=data_rec)
            sync_checkpoint_name = (
                f"sync-model_version-{model_version}-iter-{0}-epoch-{0}.pt"
            )
            sync_checkpoint_manager.save_checkpoint(
                checkpoint, sync_checkpoint_name, is_best=False
            )
        checkpoint = optimizer_entries = None

    sync_manager = SyncManager(
        parameter_client,
        task,
        args.sync_mode,
        args.sync_steps,
        dist_training=dist_training,
        master_process=master_process,
        device=device,
        logger=logger,
        rpc_worker_rank=args.rpc_worker_rank,
        fstats=fstats,
        model_version=model_version if master_process else None,
        ps_reconnect=args.ps_reconnect,
        model_args=config.model.model_dump(mode="json"),
    )
    if resumed_iter is not None and args.sync_mode == "sync":
        # keep the step-based sync schedule of the resumed run: the big steps done before resumed_iter count
        sync_manager.big_steps_since_last_sync = (
            (iter_num // config.gradient_accumulation_steps) % args.sync_steps
        )

    model.train()
    local_optimizer.zero_grad(set_to_none=True)
    print_color("starting training...", "yellow")
    # Initialize sync round counter for termination
    sync_round_count = 0
    # resume: replay the data stream up to the restored iteration (same batches, same epoch as without the stop)
    skip_batches = start_iter = iter_num
    first_iter = True
    for epoch in range(config.num_epochs):
        # Terminate training if reached maximum sync rounds
        if args.max_sync_rounds >= 0 and sync_round_count >= args.max_sync_rounds:
            break

        if master_process and fstats:
            fstats.epoch_curr = epoch
            # optimizer (big) steps per epoch: len(train_loader) is already the number of batches
            # (iterations) per epoch, of which every gradient_accumulation_steps-th steps the optimizer
            fstats.step_tot = len(train_loader) // max(1, config.gradient_accumulation_steps)

        logger.info(f"epoch {epoch:05d} " f"| num_steps_per_epoch {len(train_loader)} ")
        for batch in train_loader:
            if skip_batches > 0:
                skip_batches -= 1
                continue
            if master_process and fstats:
                fstats.step_curr = iter_num
            if first_iter:
                first_iter = False
                if resumed_iter is not None:
                    logger.info(f"Data stream advanced by {start_iter} batches to epoch {epoch} "
                                f"({time.time() - t0:.2f} s since the start of the training loop)")
                very_first_iter_start_time_ms = (time.time() - t0) * 1000
                print_color(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms",
                    "yellow",
                )
                logger.info(
                    f"Time to start the very first iteration: {very_first_iter_start_time_ms:.2f}ms"
                )
                task.log_first_batch(batch, logger)
            batch = task.batch_to_device(batch, device, device_type)

            # determine and set the learning rate for this iteration
            lr = (
                get_lr(
                    iter_num,
                    config.warmup_iters,
                    config.learning_rate,
                    config.lr_decay_iters,
                    config.min_lr,
                )
                if config.decay_lr
                else config.learning_rate
            )
            for param_group in local_optimizer.param_groups:
                param_group["lr"] = lr

            if master_process and fstats:
                fstats.lr_curr = lr

            # evaluate the loss on train/val sets and write checkpoints
            # (not up to the iteration resumed from a regular checkpoint: the resumed run evaluated it and wrote the
            # checkpoint there)
            if (iter_num + 1) % config.eval_interval == 0 and iter_num > no_eval_until:
                eval_results = task.evaluate(model, val_loader, config)
                val_loss = eval_results["val_loss"]
                if master_process:
                    print(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| val loss {val_loss:.4f}"
                    )
                    logger.info(
                        f"epoch {epoch:05d} "
                        f"| step {iter_num:010d} "
                        f"| val loss {val_loss:.4f}"
                    )
                    task.log_eval(eval_results, epoch, iter_num, logger)

                    # current validation loss
                    if fstats:
                        fstats.loss_eval = val_loss.item()
                        fstats.eval_f1 = eval_results.get("f1")
                        fstats.eval_em = eval_results.get("exact_match")
                        fstats.report(evaluated=True)

                is_best = val_loss < best_val_loss
                if is_best or config.always_save_checkpoint:
                    if is_best:
                        best_val_loss = (
                            val_loss  # update the best validation loss on all rank
                        )
                    if iter_num > 0:
                        # Save the checkpoint (the optimizer entries: a collective under FSDP, the full state on rank 0)
                        optimizer_entries = task.optimizer_checkpoint(model, local_optimizer, sync=False)
                        if dist_training:
                            cpu_state = full_state_dict(model)  # a collective on every rank

                            if master_process:
                                checkpoint = make_checkpoint(cpu_state, optimizer_entries, config, iter_num,
                                                             best_val_loss, data=data_rec)

                                curr_epoch = (
                                    f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                                )
                        else:
                            checkpoint = make_checkpoint(raw_model.state_dict(), optimizer_entries, config, iter_num,
                                                         best_val_loss, data=data_rec)

                            curr_epoch = (
                                f"{iter_num}-{epoch}-{round(val_loss.item(), 4)}.pt"
                            )

                        # Save the best checkpoint
                        if master_process:
                            if is_best:
                                best_checkpoint_name = f"best-{curr_epoch}"
                                print(f"saving best checkpoint to {config.out_dir}")
                                start_time = time.time()
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, best_checkpoint_name, is_best=True, latest=True
                                )
                                end_time = time.time()
                                logger.info(f"Time taken to save best checkpoint: {end_time - start_time:.2f} seconds")
                            else:
                                print(f"saving checkpoint to {config.out_dir}")
                                start_time = time.time()
                                checkpoint_manager.save_checkpoint(
                                    checkpoint, curr_epoch, is_best=False, latest=True
                                )
                                end_time = time.time()
                                logger.info(f"Time taken to save checkpoint: {end_time - start_time:.2f} seconds")

            if dist_training:
                # Perform gradient accumulation steps (if dist training)
                with (
                    model.no_sync()
                    if (iter_num + 1) % config.gradient_accumulation_steps != 0
                    else nullcontext()
                ):
                    loss = task.forward_and_backward(
                        model, batch, config, config.gradient_accumulation_steps
                    )
            else:
                loss = task.forward_and_backward(model, batch, config, None)
            if (iter_num + 1) % config.gradient_accumulation_steps == 0:
                sync_manager.on_big_step()

                # clip the gradients if necessary
                if config.grad_clip != 0.0:
                    if dist_training:
                        model.clip_grad_norm_(config.grad_clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            task.trainable_params(model), config.grad_clip
                        )
                local_optimizer.step()
                # flush the gradients as soon as we can, no need for this memory anymore
                local_optimizer.zero_grad(set_to_none=True)

                # sync() is False when the round was replaced by a reconnect (--ps_reconnect): not a completed round
                if sync_manager.should_sync() and sync_manager.sync(model, global_sync_model, iter_num):

                    # Increment sync round count and exit if reached max (a task may first write the
                    # sync checkpoint of that last round)
                    sync_round_count += 1
                    last_round = args.max_sync_rounds >= 0 and sync_round_count >= args.max_sync_rounds
                    if last_round and not task.checkpoint_last_sync_round:
                        break

                    # the optimizer entries of the sync checkpoint: a collective under FSDP
                    optimizer_entries = (task.optimizer_checkpoint(model, local_optimizer, sync=True)
                                         if args.save_on_sync else None)
                    if args.save_on_sync and master_process:
                        print_color(
                            f"Saving checkpoint at global sync (iter {iter_num})",
                            "cyan",
                        )
                        logger.info(
                            f"Saving checkpoint at global sync (iter {iter_num})"
                        )

                        checkpoint = make_checkpoint(
                            global_sync_model.state_dict() if dist_training else model.state_dict(),
                            optimizer_entries, config, iter_num, best_val_loss, sync=True, data=data_rec,
                        )

                        sync_checkpoint_name = f"sync-model_version-{sync_manager.model_version}-iter-{iter_num}-epoch-{epoch}.pt"
                        sync_checkpoint_manager.save_checkpoint(
                            checkpoint, sync_checkpoint_name, is_best=False
                        )
                    optimizer_entries = None

                    if last_round:
                        if master_process:
                            print_color(
                                f"Reached max_sync_rounds={args.max_sync_rounds} at iter {iter_num}, stopping",
                                "yellow",
                            )
                            logger.info(
                                f"Reached max_sync_rounds={args.max_sync_rounds} at iter {iter_num}, stopping"
                            )
                        break
            # timing and logging
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            log_now = task.log_step_now(iter_num, config)
            if log_now:
                if dist_training:
                    # get loss as float. note: this is a CPU-GPU sync point
                    # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
                    lossf = loss.item()
                    lossf *= config.gradient_accumulation_steps
                else:
                    # Keep the loss tensor (it formats like its .item()): converting here frees it one step
                    # earlier and shifts the CUDA caching allocator's reserved memory in the step line.
                    # The exporter gets a float below.
                    lossf = loss
            if log_now and master_process:
                # Capture the max GPU memory usage (zeros without a visible GPU)
                reserved_memory, allocated_memory, peak_allocated, max_reserved = cuda_memory_mb()

                print(
                    f"epoch {epoch:05d} "
                    f"| step {iter_num:010d} "
                    f"| loss {lossf:.4f} "
                    f"| time {dt * 1000:.2f}ms "
                    f"| reserved memory {reserved_memory:.2f} MB"
                    f"| allocated memory {allocated_memory:.2f} MB"
                    f"| peak allocated memory {peak_allocated:.2f} MB"
                    f"| max reserved memory {max_reserved:.2f} MB"
                )
                logger.info(
                    f"epoch {epoch:05d} "
                    f"| step {iter_num:010d} "
                    f"| loss {lossf:.4f} "
                    f"| time {dt * 1000:.2f}ms "
                    f"| reserved memory {reserved_memory:.2f} MB"
                    f"| allocated memory {allocated_memory:.2f} MB"
                    f"| peak allocated memory {peak_allocated:.2f} MB"
                    f"| max reserved memory {max_reserved:.2f} MB"
                )
            elif log_now:
                # Capture the max GPU memory usage (zeros without a visible GPU)
                reserved_memory, allocated_memory, peak_allocated, max_reserved = cuda_memory_mb()

                logger.info(
                    f"epoch {epoch:05d} "
                    f"| step {iter_num:010d} "
                    f"| loss {lossf:.4f} "
                    f"| time {dt * 1000:.2f}ms "
                    f"| reserved memory {reserved_memory:.2f} MB"
                    f"| allocated memory {allocated_memory:.2f} MB"
                    f"| peak allocated memory {peak_allocated:.2f} MB"
                    f"| max reserved memory {max_reserved:.2f} MB"
                )

            if log_now and master_process and fstats:
                # Only on logged iterations: the loss and the memory figures exist only there (before, the
                # exporter reported every iteration with the last logged values, and failed on iteration 0
                # when log_interval > 1 left them undefined)
                fstats.loss_train = float(lossf)  # the exporter accepts only int/float (a tensor was dropped)
                fstats.mem_curr = allocated_memory
                fstats.mem_peak = peak_allocated
                fstats.mem_resv = reserved_memory
                fstats.mem_resv_max = max_reserved
                fstats.report()

            # Reset the max GPU memory usage
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            task.on_step(iter_num, sync_round_count)

            iter_num += 1

    # Clean up gRPC client
    if master_process:
        parameter_client.close()
    
    # Flush the telemetry queue and stop its writer thread (every process that created an exporter)
    if fstats:
        _ON_FAILURE.remove(fstats.close)
        fstats.close()

    # Sleep to make sure all metrics are exported and GPU logging thread has time to finish.
    time.sleep(5)


def evaluate_only(task, model, val_loader, config, logger, fstats, master_process, iter_num):
    """``eval_only: true``: one evaluation of the model as built (``init_from``), its lines as in training, then the
    end of the run (no training step, no parameter server)."""
    results = task.evaluate(model, val_loader, config)
    if master_process:
        line = f"epoch {0:05d} | step {iter_num:010d} | val loss {results['val_loss']:.4f}"
        print(line)
        logger.info(line)
        task.log_eval(results, 0, iter_num, logger)
        print_color("eval_only: evaluated once, exiting without training", "yellow")
        logger.info("eval_only: evaluated once, exiting without training")
        if fstats:
            fstats.step_curr = iter_num
            fstats.loss_eval = float(results["val_loss"])
            fstats.eval_f1 = results.get("f1")
            fstats.eval_em = results.get("exact_match")
            fstats.report(evaluated=True)
    if fstats:
        _ON_FAILURE.remove(fstats.close)
        fstats.close()


def load_initial_state(model, payload):
    """Load the initial model of worker 0 (its state dict) into the model this client built from its YAML."""
    try:
        model.load_state_dict(payload["state"])
    except RuntimeError as e:
        raise RuntimeError(f"the initial model of worker 0 does not fit the model of this client (do the YAML model "
                           f"sections differ? worker 0: {payload.get('model_args')}): {e}") from None


# Called before a failing client exits (the telemetry exporter's close)
_ON_FAILURE = []


def _exit_now(code, message=None):
    """End a failing client at once: the message (one line), the failure hooks, the log files flushed, then
    os._exit. A normal interpreter exit takes about 80 s on a GPU run: torch's DataLoader registers, for persistent
    workers with pinned memory, an atexit hook per worker that joins it with a 5 s timeout; after an uncaught
    exception the loaders are still alive at exit, their workers never got the stop signal, and two loaders of 8
    workers cost 16 x 5 s. The workers end by themselves once this process is gone."""
    if message:
        print(message, file=sys.stderr, flush=True)
        log = logging.getLogger("Training Log")
        if log.handlers:   # the run's log file (before it exists, the line above is all)
            log.error(message)
    for hook in list(_ON_FAILURE):
        try:
            hook()
        except Exception as e:
            print(f"(while exiting: {e})", file=sys.stderr)
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def run():
    """Entry point: main(); a failure ends the process promptly with exit code 1 (130 on Ctrl-C): a parameter
    server error as its one-line message, any other exception with its traceback."""
    try:
        main()
    except (ParameterServerError, ConfigError) as e:
        _exit_now(1, str(e))
    except KeyboardInterrupt:
        _exit_now(130, "interrupted")
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        _exit_now(1)


if __name__ == "__main__":
    run()
