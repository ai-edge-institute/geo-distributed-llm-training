from distutils.version import LooseVersion
import torch
import torch.cuda.nccl as nccl
import torch.distributed as dist

from torch.distributed.fsdp import (
    # FullyShardedDataParallel as FSDP,
    # CPUOffload,
    MixedPrecision,
    # BackwardPrefetch,
    # ShardingStrategy,
)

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