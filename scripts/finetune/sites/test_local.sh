#!/bin/bash
############################### Notes ###############################
# Quick single-machine hybrid-LoRA demo: one parameter server and SITE_PS_WORKERS (2 or 3)
# clients sharing one local GPU, each in its own tmux pane.
# Settings: scripts/finetune/sites/.env (see .env.example) or the environment;
# SITE_PS_ADDR defaults to localhost here. Lower SITE_PS_SYNC_SECONDS for a livelier demo.
# Telemetry (GDLT_INFLUX_URL set; VIS_INFLUX_* still read): PS and clients share the run tag GDLT_RUN_NAME
# (default hybrid_demo); each client keeps its own run directory (<run>_client<r>).
# Stop it with: tmux kill-session -t "$SESSION_NAME"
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
INFLUX_ENV="GDLT_INFLUX_URL=$INFLUX_URL GDLT_INFLUX_ORG=${GDLT_INFLUX_ORG:-${VIS_INFLUX_ORG:-}} GDLT_INFLUX_TOKEN=${GDLT_INFLUX_TOKEN:-${VIS_INFLUX_TOKEN:-}} GDLT_INFLUX_BUCKET=${GDLT_INFLUX_BUCKET:-${VIS_INFLUX_BUCKET:-}}"
PS_STATS=${INFLUX_URL:+--enable_stats_upload --run_name $GDLT_RUN_NAME}
CLIENT_ENV="cd $ROOT && export PYTHONPATH=$ROOT CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${SITE_OMP_NUM_THREADS:-${OMP_NUM_THREADS:-4}} $INFLUX_ENV"
client_cmd() {
  echo "$CLIENT_ENV && $PY -m client.main --rpc_master_addr $PS_ADDR --rpc_master_port $PS_PORT --rpc_num_workers $NUM_WORKERS --rpc_worker_rank $1 --config $RUN_CONFIG --run_name_suffix client$1 ${INFLUX_URL:+--enable_stats_upload} ${SITE_EXTRA_ARGS:-}; read -p 'client $1 exited, press Enter'"
}

# kill an existing session and start a new one
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "Killing existing tmux session: $SESSION_NAME"
  tmux kill-session -t "$SESSION_NAME"
fi

# pane 0: the parameter server (CPU)
tmux new-session -d -s "$SESSION_NAME" \
  "bash -c 'cd $ROOT && export $INFLUX_ENV && PYTHONPATH=$ROOT CUDA_VISIBLE_DEVICES= $PY -m server.parameter_server --task_type finetune --adaptation $ADAPTATION --rpc_master_port $PS_PORT --rpc_num_workers $NUM_WORKERS --sync_seconds $SYNC_SECONDS $PS_STATS; read -p \"PS exited, press Enter\"'"
sleep 3

# panes 1..N: the workers
tmux split-window -h -t "$SESSION_NAME:0.0" "bash -c \"$(client_cmd 0)\""
tmux split-window -v -t "$SESSION_NAME:0.1" "bash -c \"$(client_cmd 1)\""
if [ "$NUM_WORKERS" -ge 3 ]; then
  tmux split-window -v -t "$SESSION_NAME:0.2" "bash -c \"$(client_cmd 2)\""
fi

# last pane: GPU monitor, when available
if command -v nvitop >/dev/null 2>&1; then
  tmux split-window -v -t "$SESSION_NAME:0.0" "nvitop"
fi

tmux select-layout -t "$SESSION_NAME" tiled
tmux attach-session -t "$SESSION_NAME"
