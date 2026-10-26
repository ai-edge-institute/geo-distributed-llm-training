#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_llama_utaustin.sh [num_gpus] [ps_host]
# Defaults come from sites.env (copy of sites.env.example) when present; arguments win.
# All cards of the node are used unless SITE_CUDA_ID is set; one torchrun process per card, so with SITE_CUDA_ID
# num_gpus defaults to its number of cards and must agree with it (without it num_gpus defaults to 4).
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi
. scripts/pretrain/_cards.sh

NUM_GPUS=${1:-${NUM_GPUS:-}}
if [ -z "${SITE_CUDA_ID:-}" ] && [ -z "$NUM_GPUS" ]; then NUM_GPUS=4; fi
gdlt_cards "${SITE_CUDA_ID:-}" "$NUM_GPUS"
PS_ADDR=${2:-${SITE_PS_ADDR:?parameter-server host: argument 2 or SITE_PS_ADDR in sites.env}}
PS_PORT=${SITE_PS_PORT:-4242}
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS=(--enable_stats_upload)
    if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi   # the PS's run tag
fi
export GDLT_SITE=${GDLT_SITE:-utaustin}   # site tag of the telemetry
echo "Running with $NPROC GPUs"

torchrun --standalone --nproc_per_node=$NPROC -m client.main --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "1" --rpc_master_addr="$PS_ADDR" --rpc_master_port="$PS_PORT" "${STATS_ARGS[@]}"
