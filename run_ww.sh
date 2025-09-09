#!/bin/bash

############################### Notes ###############################
# This script is used for a quick start on hybrid-lora training demo.
#   It will run a parameter server and 2 clients sharing a single
#   local GPU. You're recommended to reduce `global_sync_iters`
#   from `./config/question_answering.yaml` for a better demo.

# Quick op - kill tmux:     tmux kill-session -t ww_hybrid_lora
#####################################################################

# global config
SESSION_NAME="ww_hybrid_lora"
CONDA_ENV_NAME="kevin_e2e"
RPC_MASTER_PORT=4249
ACTIVE_GPU=0
NUM_WORKERS=2
# PS_IP_ADDR="18.224.169.166"
PS_IP_ADDR="localhost"

# kill existed sessions and start a new one
tmux has-session -t $SESSION_NAME 2>/dev/null
if [ $? -eq 0 ]; then
    echo "Killing existing tmux session: $SESSION_NAME"
    tmux kill-session -t $SESSION_NAME
fi
tmux new-session -d -s $SESSION_NAME

# pane 0: start the parameter server
tmux send-keys -t "$SESSION_NAME:0.0" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && python3 parameter_server.py --rpc_master_port $RPC_MASTER_PORT --rpc_num_workers ${NUM_WORKERS}'" C-m
  # "bash -lc 'conda activate $CONDA_ENV_NAME'" C-m

# python3 parameter_server.py --rpc_master_port 4249 --rpc_num_workers 2

# pane 1: worker-0
tmux split-window -h -t "$SESSION_NAME:0.0" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && export OMP_NUM_THREADS=4 && python train.py --local_rank ${ACTIVE_GPU} --rpc_master_addr ${PS_IP_ADDR} --rpc_master_port $RPC_MASTER_PORT --rpc_num_workers ${NUM_WORKERS} --rpc_worker_rank 0 --config config/question_answering.yaml'"

# pane 2: worker-1
tmux split-window -v -t "$SESSION_NAME:0.1" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && export OMP_NUM_THREADS=4 && python train.py --local_rank ${ACTIVE_GPU} --rpc_master_addr ${PS_IP_ADDR} --rpc_master_port $RPC_MASTER_PORT --rpc_num_workers ${NUM_WORKERS} --rpc_worker_rank 1 --config config/question_answering.yaml'"

if [ "${NUM_WORKERS}" -ge 3 ]; then
  tmux split-window -v -t "$SESSION_NAME:0.2" \
    "bash -lc 'conda activate $CONDA_ENV_NAME && export OMP_NUM_THREADS=4 && python train.py --local_rank ${ACTIVE_GPU} --rpc_master_addr ${PS_IP_ADDR} --rpc_master_port $RPC_MASTER_PORT --rpc_num_workers ${NUM_WORKERS} --rpc_worker_rank 2 --config config/question_answering.yaml'"
fi

# pane 3: gpu resource monitor
tmux split-window -v -t "$SESSION_NAME:0.0" \
  "bash -lc 'nvitop'"

# attach to the session
tmux select-layout -t $SESSION_NAME tiled
tmux attach-session -t $SESSION_NAME
