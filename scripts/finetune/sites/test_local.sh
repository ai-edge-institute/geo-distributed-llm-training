#!/bin/bash
############################### Notes ###############################
# Quick single-machine hybrid-LoRA demo: one parameter server and SITE_PS_WORKERS clients sharing
# one local GPU, each in its own tmux pane (the Makefile target test_local_pipeline_begin).
# Settings: scripts/finetune/sites/.env (see .env.example) or the environment;
# SITE_PS_ADDR defaults to localhost here. Lower SITE_PS_SYNC_SECONDS for a livelier demo.
# Telemetry (GDLT_INFLUX_URL set; VIS_INFLUX_* still read): PS and clients share the run tag GDLT_RUN_NAME
# (default hybrid_demo); each client keeps its own run directory (<run>_client<r>).
#####################################################################
cd "$(dirname "$(readlink -f "$0")")/../../.."   # repo root
ENV_FILE=${ENV_FILE:-scripts/finetune/sites/.env}
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi

SESSION_NAME=${SESSION_NAME:-hybrid_lora_demo}
PS_ADDR=${SITE_PS_ADDR:-localhost}
PS_PORT=${SITE_PS_PORT:-4249}
NUM_WORKERS=${SITE_PS_WORKERS:-2}
SYNC_SECONDS=${SITE_PS_SYNC_SECONDS:-60}
GPU=${SITE_CUDA_ID:-0}
PY=${SITE_PYTHON:-python}
CONFIG=${SITE_CONFIG:-client/config/question_answering.yaml}
ADAPTATION=${SITE_ADAPTATION:-hybrid_lora}
ROOT=$PWD
GDLT_RUN_NAME=${GDLT_RUN_NAME:-hybrid_demo}
RUN_CONFIG=${RUN_CONFIG:-runs/hybrid_demo_config.yaml}
mkdir -p "$(dirname "$RUN_CONFIG")"
$PY scripts/finetune/make_config.py "$CONFIG" "$RUN_CONFIG" adaptation="$ADAPTATION" run_name="$GDLT_RUN_NAME" || exit 1

# InfluxDB settings for every process (GDLT_INFLUX_*, else the older VIS_INFLUX_* names)
INFLUX_URL=${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}

# The Makefile's tmux demo with the finetuning values: the PS (CPU) with --task_type finetune, NUM_WORKERS
# single-process clients on card GPU, client r in its own run directory <run>_client<r> (--run_name_suffix) under
# the shared run tag of the YAML; with InfluxDB the PS uploads under GDLT_RUN_NAME and the clients with
# --enable_stats_upload. Stop it with: tmux kill-session -t "$SESSION_NAME"
exec make -C "$ROOT" test_local_pipeline_begin \
  TEST_TMUX_SESSION="$SESSION_NAME" SITE_CONDA_ENV= SITE_PYTHON="$PY" SITE_CUDA_ID="$GPU" PPORT="$PS_PORT" \
  DEMO_CONFIG="$RUN_CONFIG" DEMO_CLIENTS="$NUM_WORKERS" DEMO_PS_SYNC="$SYNC_SECONDS" DEMO_PS_ADDR="$PS_ADDR" \
  DEMO_PS_ARGS="--task_type finetune --adaptation $ADAPTATION" DEMO_LAUNCH="$PY -m" DEMO_RUN_SUFFIX=client \
  DEMO_CLIENT_ARGS="${INFLUX_URL:+--enable_stats_upload} ${SITE_EXTRA_ARGS:-}" \
  DEMO_ENV="PYTHONPATH=$ROOT OMP_NUM_THREADS=${SITE_OMP_NUM_THREADS:-${OMP_NUM_THREADS:-4}}" \
  GDLT_INFLUX_URL="$INFLUX_URL" GDLT_INFLUX_ORG="${GDLT_INFLUX_ORG:-${VIS_INFLUX_ORG:-}}" \
  GDLT_INFLUX_TOKEN="${GDLT_INFLUX_TOKEN:-${VIS_INFLUX_TOKEN:-}}" \
  GDLT_INFLUX_BUCKET="${GDLT_INFLUX_BUCKET:-${VIS_INFLUX_BUCKET:-}}" \
  GDLT_RUN_NAME="${INFLUX_URL:+$GDLT_RUN_NAME}"
