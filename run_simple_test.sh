#!/bin/bash
echo "Number of Processors: $1"
echo "Parameter Server IP: $2"
echo "Telemetry Collection Endpoint: $3"
export OMP_NUM_THREADS=16
export OTEL_EXPORTER_OTLP_ENDPOINT=$3:4317
export OTEL_SERVICE_NAME="test"
export CUDA_VISIBLE_DEVICES=2,3
torchrun --standalone --nproc_per_node=2 -m client.train --config "client/config/openwebtext.yaml" --use_low_precision --rpc_worker_rank "0" --rpc_master_addr="localhost"
    # --restore_from_failure