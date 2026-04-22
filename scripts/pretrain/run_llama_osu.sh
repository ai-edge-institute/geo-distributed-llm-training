#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export NUM_GPUS=$1
export RPC_MASTER_ADDR=$2
export CUDA_VISIBLE_DEVICES=0
echo "Running with $NUM_GPUS GPUs"

torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.train --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "0" --rpc_master_addr=$RPC_MASTER_ADDR --disable_opentele --save_on_sync 
