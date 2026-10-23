#!/bin/bash
# Wisconsin client: rank 1 of PS0, telemetry Worker 2, 2 GPUs.
# 2025 compression experiment (vis-main-compression, tag compression_y2025_v1.0). Hosts and settings come from
# sites.env (see sites.env.example); environment variables override it.
cd "$(dirname "$(readlink -f "$0")")/../../.."   # repo root regardless of the caller's CWD
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi   # site settings: copy of sites.env.example

: "${SITE_PS0_ADDR:?set SITE_PS0_ADDR (parameter-server host) in sites.env}"
NUM_GPUS=${NUM_GPUS:-2}
if [ -n "${SITE_CUDA_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$SITE_CUDA_ID; fi
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS=(--enable_stats_upload --stats_upload_rank 2)
    # one run tag for every site and the PSs (the Wisconsin YAML has its own run_name)
    if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi
fi
export GDLT_SITE=${GDLT_SITE:-wisc}   # site tag of the telemetry

echo "Client rank 1 -> $SITE_PS0_ADDR:${SITE_PS_PORT:-4262} ($NUM_GPUS GPUs, telemetry Worker 2)"
torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.main \
    --config client/config/openwebtext_llama_wisc.yaml \
    --rpc_worker_rank 1 \
    --rpc_master_addr "$SITE_PS0_ADDR" \
    --rpc_master_port "${SITE_PS_PORT:-4262}" \
    --payload_compression "${SITE_PAYLOAD_COMPRESSION:-quant}" \
    --quantization_mode "${SITE_QUANTIZATION_MODE:-minmax_uint16}" \
    --save_on_sync \
    "${STATS_ARGS[@]}"
