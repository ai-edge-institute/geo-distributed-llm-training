#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_llama_utaustin.sh [num_gpus] [ps_host]
# Defaults come from sites.env (copy of sites.env.example) when present; arguments win.
# All cards of the node are used unless CUDA_ID is set.
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi

export NUM_GPUS=${1:-${NUM_GPUS:-4}}
export RPC_MASTER_ADDR=${2:-${RPC_MASTER_ADDR:?parameter-server host: argument 2 or RPC_MASTER_ADDR in sites.env}}
export RPC_MASTER_PORT=${RPC_MASTER_PORT:-4242}
if [ -n "${CUDA_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$CUDA_ID; fi
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS=(--enable_stats_upload)
    if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi   # the PS's run tag
fi
export GDLT_SITE=${GDLT_SITE:-utaustin}   # site tag of the telemetry
echo "Running with $NUM_GPUS GPUs"

torchrun --standalone --nproc_per_node=$NUM_GPUS -m client.main --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "1" --rpc_master_addr=$RPC_MASTER_ADDR --rpc_master_port=$RPC_MASTER_PORT "${STATS_ARGS[@]}"
