#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export CUDA_VISIBLE_DEVICES=1
echo "Number of Processors: $1"
echo "Parameter Server IP: $2"
# echo "Telemetry Collection Endpoint: $3"
# export OTEL_EXPORTER_OTLP_ENDPOINT=$3:4317
# export OTEL_SERVICE_NAME="test"
torchrun --standalone --nproc_per_node=$1 -m client.train --config "client/config/openwebtext_gpt.yaml" --rpc_worker_rank "0" --rpc_master_addr=$2 --save_on_sync --disable_opentele
