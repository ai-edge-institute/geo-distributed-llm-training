#!/bin/bash

export PS_CLIENT_COMMUNICATION_PORT=4262
export NUM_GPUS=4
export E2E3A_INFLUX_URL="http://18.191.233.196:8086"
export E2E3A_INFLUX_ORG="aiedge"
export E2E3A_INFLUX_TOKEN="e2e3a_token"

echo "Starting Client 0..."
echo "Client 0 -> PS1"
echo ""

echo "Starting Client 0 (PS1 - port $PS_CLIENT_COMMUNICATION_PORT)..."
torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.train \
    --config client/config/openwebtext_llama.yaml \
    --rpc_worker_rank 0 \
    --stats_upload_rank 1 \
    --rpc_master_addr 18.188.222.4 \
    --rpc_master_port $PS_CLIENT_COMMUNICATION_PORT \
    --payload_compression on \
    --quantization_mode minmax_uint16 \
    --huffman_coding off

echo "Client 0 stopped." 