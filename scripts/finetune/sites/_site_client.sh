#!/bin/bash
# Shared launcher for the four-site demo clients; sourced by run_<site>.sh after it sets
# SITE_NAME and SITE_RANK. Runs one hybrid-LoRA client from the repository root.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.."   # repo root
ENV_FILE=${ENV_FILE:-scripts/finetune/sites/.env}
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
: "${SITE_PS_ADDR:?set SITE_PS_ADDR (see scripts/finetune/sites/.env.example)}"

export CUDA_VISIBLE_DEVICES=${SITE_CUDA_ID:-0}
export OMP_NUM_THREADS=${SITE_OMP_NUM_THREADS:-${OMP_NUM_THREADS:-4}}
ADAPTATION=${SITE_ADAPTATION:-hybrid_lora}
PY=${SITE_PYTHON:-python}
# telemetry (docs/telemetry.md): InfluxDB from GDLT_INFLUX_* (VIS_INFLUX_* still read as a fallback); every
# site writes the run tag GDLT_RUN_NAME (else the YAML run_name), the run directory gets the site suffix
export GDLT_INFLUX_URL GDLT_INFLUX_ORG GDLT_INFLUX_TOKEN GDLT_INFLUX_BUCKET
export GDLT_SITE=${GDLT_SITE:-$(echo "$SITE_NAME" | tr '[:upper:]' '[:lower:]')}
INFLUX_URL=${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting Client ${SITE_RANK} at ${SITE_NAME} ..."
# per-site config with the adapter (scripts/finetune/make_config.py)
RUN_CONFIG=${RUN_CONFIG:-runs/site_${SITE_NAME}_config.yaml}
mkdir -p "$(dirname "$RUN_CONFIG")"
$PY scripts/finetune/make_config.py "${SITE_CONFIG:-client/config/question_answering.yaml}" "$RUN_CONFIG" \
    adaptation="$ADAPTATION" ${GDLT_RUN_NAME:+run_name="$GDLT_RUN_NAME"} || exit 1
exec $PY -m client.main \
    --rpc_master_addr "$SITE_PS_ADDR" \
    --rpc_master_port "${SITE_PS_PORT:-4262}" \
    --rpc_num_workers "${SITE_PS_WORKERS:-4}" \
    --rpc_worker_rank "$SITE_RANK" \
    --config "$RUN_CONFIG" \
    --run_name_suffix "site_${SITE_NAME}" \
    ${INFLUX_URL:+--enable_stats_upload} \
    ${SITE_EXTRA_ARGS:-}
