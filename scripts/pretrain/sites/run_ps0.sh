#!/bin/bash
# Parameter server rank 0 of 2 (all-reduce with the other PS over gloo every SITE_PS_ALLREDUCE_INTERVAL rounds).
# 2025 compression experiment (vis-main-compression). Settings from sites.env (see sites.env.example).
cd "$(dirname "$(readlink -f "$0")")/../../.."   # repo root regardless of the caller's CWD
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi   # site settings: copy of sites.env.example

: "${SITE_PS_DIST_MASTER_ADDR:?set SITE_PS_DIST_MASTER_ADDR (address of PS rank 0 for the PS group) in sites.env}"
NUM_WORKERS=${SITE_PS0_WORKERS:-1}
export GDLT_SITE=${GDLT_SITE:-ps0}   # site tag of the PS telemetry (two PSs of one run need different sites)
# telemetry (docs/telemetry.md): --enable_stats_upload when GDLT_INFLUX_URL (or VIS_INFLUX_URL) is set, run tag
# GDLT_RUN_NAME when set; GDLT_RUN_NAME without a URL prints 'telemetry off' and starts without telemetry
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS+=(--enable_stats_upload)
elif [ -n "${GDLT_RUN_NAME:-}" ]; then
    echo "telemetry off: GDLT_INFLUX_URL is not set" >&2
fi
if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi
echo "PS rank 0/2, port ${SITE_PS_PORT:-4262}, $NUM_WORKERS worker(s), all-reduce every ${SITE_PS_ALLREDUCE_INTERVAL:-1} round(s)"
python -m server.parameter_server \
    --rpc_master_port "${SITE_PS_PORT:-4262}" \
    --rpc_num_workers "$NUM_WORKERS" \
    --sync_seconds "${SITE_PS_SYNC_SECONDS:-1200}" \
    --ps_rank 0 \
    --num_ps 2 \
    --ps_sync_interval "${SITE_PS_ALLREDUCE_INTERVAL:-1}" \
    --dist_master_addr "$SITE_PS_DIST_MASTER_ADDR" \
    --dist_master_port "${SITE_PS_DIST_MASTER_PORT:-39500}" \
    --payload_compression "${SITE_PAYLOAD_COMPRESSION:-quant}" \
    --quantization_mode "${SITE_QUANTIZATION_MODE:-minmax_uint16}" \
    "${STATS_ARGS[@]}"
