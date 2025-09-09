#!/bin/bash

export NUM_GPUS=4
export RPC_MASTER_ADDR=$1
# export CUDA_VISIBLE_DEVICES=0
export RPC_MASTER_PORT=4262
export E2E3A_INFLUX_URL="http://18.191.139.121:8086"
export E2E3A_INFLUX_ORG="aiedge"
export E2E3A_INFLUX_TOKEN="e2e3a_token"

echo "Running with $NUM_GPUS GPUs"

# --disable_stats_upload 

torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.train --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "1" --rpc_master_addr=${RPC_MASTER_ADDR} --rpc_master_port=${RPC_MASTER_PORT}  --rpc_master_addr=$RPC_MASTER_ADDR 