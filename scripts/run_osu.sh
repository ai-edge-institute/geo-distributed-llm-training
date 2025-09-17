#!/bin/bash

export CUDA_VISIBLE_DEVICES=2,3
export PS_CLIENT_COMMUNICATION_PORT=4262
export NUM_GPUS=2
export E2E3A_INFLUX_URL="http://18.191.233.196:8086"
export E2E3A_INFLUX_ORG="aiedge"
export E2E3A_INFLUX_TOKEN="e2e3a_token"

echo "Starting Client 0..."
echo "Client 0 -> PS0"
echo ""

echo "Starting Client 0 (PS0 - port $PS_CLIENT_COMMUNICATION_PORT)..."
torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.train \
    --config client/config/openwebtext_llama.yaml \
    --rpc_worker_rank 0 \
    --stats_upload_rank 0 \
    --rpc_master_addr 18.216.218.107 \
    --rpc_master_port $PS_CLIENT_COMMUNICATION_PORT \
    --payload_compression on \
    --quantization_mode minmax_uint16 \
    --huffman_coding off \
    --save_on_sync

echo "Client 0 stopped." 