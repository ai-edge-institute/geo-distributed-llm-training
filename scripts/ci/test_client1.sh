#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Start Client 1 connecting to PS1
# Client 1 -> PS1 (port 60002)

export CUDA_VISIBLE_DEVICES=2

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
    --save_on_sync

echo "Client 1 stopped." 