#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_llama_osu.sh [num_gpus] [ps_host]
# Defaults come from sites.env (copy of sites.env.example) when present; arguments win.
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi

NUM_GPUS=${1:-${NUM_GPUS:-1}}
PS_ADDR=${2:-${SITE_PS_ADDR:?parameter-server host: argument 2 or SITE_PS_ADDR in sites.env}}
PS_PORT=${SITE_PS_PORT:-4242}
export CUDA_VISIBLE_DEVICES=${SITE_CUDA_ID-0}
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS=(--enable_stats_upload)
    if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi   # the PS's run tag
fi
export GDLT_SITE=${GDLT_SITE:-osu}   # site tag of the telemetry
echo "Running with $NUM_GPUS GPUs"

torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.main --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "0" --rpc_master_addr="$PS_ADDR" --rpc_master_port="$PS_PORT" --save_on_sync "${STATS_ARGS[@]}"
