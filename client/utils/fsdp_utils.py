from distutils.version import LooseVersion
import torch
import torch.cuda.nccl as nccl
import torch.distributed as dist

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullOptimStateDictConfig,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
import torch.distributed.checkpoint.state_dict as dcp_state_dict

from client.utils.utils import print_color

def bfloat_support():
    # From https://github.com/pytorch/examples/blob/a38cbfc6f817d9015fc67a6309d3a0be9ff94ab6/distributed/FSDP/utils/environment.py

    # Copyright (c) 2022 Meta Platforms, Inc. and its affiliates.
    # All rights reserved.
    #
    # This source code is licensed under the Apache-style license found in the
    # LICENSE file in the root directory of this source tree.

    # This is a simple check to confirm that your current server has full bfloat support -
    # both GPU native support, and Network communication support.

    # Be warned that if you run on V100 without a check like this, you will be running without native Bfloat16
    # support and will find significant performance degradation (but it will not complain via an error).
    # Hence the reason for a checker!

    # global flag that confirms ampere architecture, cuda version and
    # nccl version to verify bfloat16 native support is ready

    return (
        torch.version.cuda
        and torch.cuda.is_bf16_supported()
        and LooseVersion(torch.version.cuda) >= "11.0"
        and dist.is_nccl_available()    # FIXME: can we train mixed precision FSDP without NCCL?
        and nccl.version() >= (2, 10)
    )

class MixedPrecisionPolicies:
    # FP16 (Half Precision): designed to reduce memory usage and increase computational speed, commonly used in deep learning and graphics applications.
    # BF16 (BFloat16): offering a larger numerical range similar to FP32, primarily used to accelerate machine learning tasks while maintaining stability and performance.

    # requires grad scaler in main loop
    fpSixteen = MixedPrecision(
        param_dtype=torch.float16,
        # Gradient communication precision.
        reduce_dtype=torch.float16,
        # Buffer precision.
        buffer_dtype=torch.float16,
    )

    bfSixteen = MixedPrecision(
        param_dtype=torch.bfloat16,
        # Gradient communication precision.
        reduce_dtype=torch.bfloat16,
        # Buffer precision.
        buffer_dtype=torch.bfloat16,
    )

    bfSixteen_working = MixedPrecision(
        param_dtype=torch.float32,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )

    fp32_policy = MixedPrecision(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.float32,
    )

# ---------------------------------------------------------------------------------------------------------------
# FSDP helpers of both tasks and the entry point (survey finding 10); only the wrap policy is per task.

def sharding_strategy(name):
    """The FSDP ``ShardingStrategy`` of the YAML ``sharding_strategy`` (``full_shard`` | ``no_shard``)."""
    if name == "full_shard":
        return ShardingStrategy.FULL_SHARD
    if name == "no_shard":
        return ShardingStrategy.NO_SHARD
    raise ValueError("Unknown sharding strategy")


def fsdp_policy(config, wrapping_policy):
    """``(sharding_strategy, mixed_precision_policy, wrapping_policy)`` of the FSDP wrap.

    The mixed precision is bf16 (``MixedPrecisionPolicies.bfSixteen``) when ``bfloat_support()``, else float32
    parameters with bf16 reduction (``bfSixteen_working``); ``wrapping_policy`` is the task's auto-wrap policy.
    """
    model_sharding_strategy = sharding_strategy(config.sharding_strategy)
    if bfloat_support():
        print_color(f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP", "yellow")
        mp_policy = MixedPrecisionPolicies.bfSixteen
    else:
        print_color(f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), "
                    f"falling back to float32 computation", "yellow")
        # XXX: can be unstable as we calc with fp32 but update with fp16
        mp_policy = MixedPrecisionPolicies.bfSixteen_working
    return model_sharding_strategy, mp_policy, wrapping_policy


def full_state_dict(model):
    """The full (unsharded) state dict of an FSDP model on rank 0, offloaded to the CPU (other ranks get an
    empty dict). A collective: every rank calls it."""
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        return model.state_dict()


def load_state_from_rank0(model, state_dict, *, master_process, strict=True):
    """Load ``state_dict`` (a full state dict, given on the master process) into the FSDP ``model`` of every
    rank: rank 0 passes it with ``broadcast_from_rank0``, the other ranks pass ``{}`` (non-strict) and receive
    their shards (``torch.distributed.checkpoint.state_dict.set_model_state_dict``). A collective; the dict is
    passed as it is (it may be filled with the model's other keys). Returns ``set_model_state_dict``'s result."""
    if master_process:
        options = dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=strict)
        return dcp_state_dict.set_model_state_dict(model=model, model_state_dict=state_dict, options=options)
    options = dcp_state_dict.StateDictOptions(strict=False, full_state_dict=True, broadcast_from_rank0=True)
    return dcp_state_dict.set_model_state_dict(model=model, model_state_dict={}, options=options)


# Optimizer state under FSDP (issue #56, F12). Every rank's optimizer holds the state of its own shard of the flat
# parameters; a checkpoint holds the full (unsharded) state, keyed by parameter name, gathered on rank 0, and a resumed
# run gives every rank its shard of it. The checkpoint's ``optimizer_format`` says which form it holds.
OPTIM_FORMAT_LOCAL = "local"       # optimizer.state_dict() of a single-process client
OPTIM_FORMAT_FSDP_FULL = "fsdp_full"   # FSDP.optim_state_dict: the full state on rank 0, keyed by parameter name


def full_optim_state_dict(model, optimizer):
    """The full optimizer state of the FSDP ``model`` (``FSDP.optim_state_dict`` with ``FULL_STATE_DICT``) on rank 0,
    offloaded to the CPU; the other ranks get an empty dict. A collective: every rank calls it."""
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                              FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        return FSDP.optim_state_dict(model, optimizer)


def load_full_optim_state_dict(model, optimizer, optim_state_dict):
    """Load a full optimizer state (``full_optim_state_dict``, read from the checkpoint on every rank) into the
    optimizer of every rank: ``FSDP.optim_state_dict_to_load`` keeps this rank's shard of every state tensor. A
    collective: every rank calls it with the same dict."""
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                              FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)):
        sharded = FSDP.optim_state_dict_to_load(model, optimizer, optim_state_dict)
    optimizer.load_state_dict(sharded)
