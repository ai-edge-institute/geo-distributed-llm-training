#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export SYNC_INTERVAL=150
export CUDA_VISIBLE_DEVICES=1
export MAX_SYNC_ROUNDS=200 # 33 hrs, with 10 mins sync interval -> 33*6 = 198 rounds

echo "Sync Interval: $SYNC_INTERVAL"
echo "Max Sync Rounds: $MAX_SYNC_ROUNDS"
# echo "Telemetry Collection Endpoint: $3"
# export OTEL_EXPORTER_OTLP_ENDPOINT=$3:4317
# export OTEL_SERVICE_NAME="test"
torchrun --standalone --nproc_per_node=1 -m client.train --config "client/config/openwebtext_0_fedavg.yaml" --rpc_worker_rank 0 --rpc_master_addr=localhost --save_on_sync --disable_opentele --sync_mode "sync" --sync_interval $SYNC_INTERVAL --max_sync_rounds $MAX_SYNC_ROUNDS --rpc_master_port 4343
