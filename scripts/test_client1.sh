#!/bin/bash

# Start Client 1 connecting to PS1
# Client 1 -> PS1 (port 60002)

export CUDA_VISIBLE_DEVICES=1

echo "Starting Client 1..."
echo "Client 1 -> PS1 (localhost:60002)"
echo ""

echo "Starting Client 1 (PS1 - port 60002)..."
python -m client.train \
    --config client/config/openwebtext_gpt.yaml \
    --rpc_master_addr localhost \
    --rpc_master_port 60002 \
    --rpc_worker_rank 0 \
    --disable_opentele \
    --save_on_sync \
    --payload_compression \
    --quantization_mode minmax_uint16 \
    # --huffman_coding

echo "Client 1 stopped." 