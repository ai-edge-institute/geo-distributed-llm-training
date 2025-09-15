#!/bin/bash

# Start Client 1 connecting to PS1
# Client 1 -> PS1 (port 60002)

export CUDA_VISIBLE_DEVICES=1

echo "Starting Client 1..."
echo "Client 1 -> PS1 (localhost:60002)"
echo ""

echo "Starting Client 1 (PS1 - port 60002)..."
python -m client.train \
    --config client/config/openwebtext_llama.yaml \
    --rpc_master_addr localhost \
    --rpc_master_port 60002 \
    --rpc_worker_rank 0 \
    --save_on_sync
    # --disable_stats_upload \

echo "Client 1 stopped." 