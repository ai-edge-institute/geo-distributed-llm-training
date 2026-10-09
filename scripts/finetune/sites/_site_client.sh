#!/bin/bash
# Shared launcher for the four-site demo clients; sourced by run_<site>.sh after it sets
# SITE_NAME and SITE_RANK. Runs one hybrid-LoRA client from the repository root.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.."   # repo root
ENV_FILE=${ENV_FILE:-scripts/finetune/sites/.env}
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
: "${PS_ADDR:?set PS_ADDR (see scripts/finetune/sites/.env.example)}"

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export ADAPTATION_METHOD=${ADAPTATION_METHOD:-hybrid_lora}
export VIS_INFLUX_URL VIS_INFLUX_ORG VIS_INFLUX_TOKEN VIS_INFLUX_BUCKET
export VIS_INFLUX_MEASUREMENT=${VIS_INFLUX_MEASUREMENT:-hybrid_lora}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting Client ${SITE_RANK} at ${SITE_NAME} ..."
exec ${PYTHON:-python} -m client.train \
    --rpc_master_addr "$PS_ADDR" \
    --rpc_master_port "${PS_PORT:-4262}" \
    --rpc_num_workers "${NUM_WORKERS:-4}" \
    --rpc_worker_rank "$SITE_RANK" \
    --config "${CONFIG:-client/config/question_answering.yaml}" \
    ${EXTRA_ARGS:-}
