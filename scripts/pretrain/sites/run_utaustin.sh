#!/bin/bash
# UT-Austin client: rank 0 of PS1, telemetry Worker 1, 4 GPUs.
# 2025 compression experiment (vis-main-compression, tag compression_y2025_v1.0). Hosts and settings come from
# sites.env (see sites.env.example); environment variables override it.
cd "$(dirname "$(readlink -f "$0")")/../../.."   # repo root regardless of the caller's CWD
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi   # site settings: copy of sites.env.example
. scripts/pretrain/_cards.sh

: "${SITE_PS1_ADDR:?set SITE_PS1_ADDR (parameter-server host) in sites.env}"
# cards: SITE_CUDA_ID (empty = the visible cards); one torchrun process per card (NUM_GPUS, default: the number of
# cards in SITE_CUDA_ID, else 4, must agree with it)
NUM_GPUS=${NUM_GPUS:-}
if [ -z "${SITE_CUDA_ID:-}" ] && [ -z "$NUM_GPUS" ]; then NUM_GPUS=4; fi
gdlt_cards "${SITE_CUDA_ID:-}" "$NUM_GPUS"
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS=(--enable_stats_upload --stats_upload_rank 1)
    # one run tag for every site and the PSs (the Wisconsin YAML has its own run_name)
    if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi
fi
export GDLT_SITE=${GDLT_SITE:-utaustin}   # site tag of the telemetry

echo "Client rank 0 -> $SITE_PS1_ADDR:${SITE_PS_PORT:-4262} ($NPROC GPUs, telemetry Worker 1)"
torchrun --standalone --nproc_per_node=$NPROC -m client.main \
    --config client/config/openwebtext_llama.yaml \
    --rpc_worker_rank 0 \
    --rpc_master_addr "$SITE_PS1_ADDR" \
    --rpc_master_port "${SITE_PS_PORT:-4262}" \
    --payload_compression "${SITE_PAYLOAD_COMPRESSION:-quant}" \
    --quantization_mode "${SITE_QUANTIZATION_MODE:-minmax_uint16}" \
    "${STATS_ARGS[@]}"
