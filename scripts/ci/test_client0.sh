#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Start Client 0 connecting to PS0
# Client 0 -> PS0 (port 60001)

export CUDA_VISIBLE_DEVICES=0

echo "Starting Client 0..."
echo "Client 0 -> PS0 (localhost:60001)"
echo ""

echo "Starting Client 0 (PS0 - port 60001)..."
python -m client.train \
    --config client/config/openwebtext_gpt.yaml \
    --rpc_master_addr localhost \
    --rpc_master_port 60001 \
    --rpc_worker_rank 0 \
    --disable_opentele \
    --save_on_sync

echo "Client 0 stopped." 