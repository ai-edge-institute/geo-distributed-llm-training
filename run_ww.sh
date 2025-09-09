#!/bin/bash

############################### Notes ###############################
# This script is used for a quick start on comm. optimization demo.

# Quick op
#   - kill tmux:     
#       tmux kill-session -t ww_pretraining
#   - before dataset prep.:
#       export HF_HOME=/research/nfs_liu_1736/william/hf_cache
#   - to disable visualization, add option --disable_stats_upload
#####################################################################

# global config
SESSION_NAME="ww_pretraining"
CONDA_ENV_NAME="kevin_pretrain"
RPC_MASTER_PORT=4262
RPC_MASTER_ADDR="localhost"
PS_SYNC_ITVL=30
N_PROC=1
ACTIVE_GPU=1

# kill existed sessions `and start a new one
tmux has-session -t $SESSION_NAME 2>/dev/null
if [ $? -eq 0 ]; then
    echo "Killing existing tmux session: $SESSION_NAME"
    tmux kill-session -t $SESSION_NAME
fi
tmux new-session -d -s $SESSION_NAME

# pane 0: start the parameter server
#   ref: ./run_ps.sh
tmux send-keys -t "$SESSION_NAME:0.0" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && python -m server.parameter_server --rpc_master_port ${RPC_MASTER_PORT} --rpc_num_workers 2 --sync_interval ${PS_SYNC_ITVL}'" C-m
# python -m server.parameter_server --rpc_master_port 4262 --rpc_num_workers 1 --sync_interval 30

# pane 1: worker-0
#   ref: ./run_openwebtext.sh
tmux split-window -h -t "$SESSION_NAME:0.0" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && export CUDA_VISIBLE_DEVICES=${ACTIVE_GPU} && torchrun --standalone --nproc_per_node=${N_PROC} -m client.train --config \"client/config/openwebtext_gpt.yaml\" --rpc_worker_rank 0 --rpc_master_addr=${RPC_MASTER_ADDR} --rpc_master_port ${RPC_MASTER_PORT} --save_on_sync '"

# pane 2: worker-1
tmux split-window -v -t "$SESSION_NAME:0.1" \
  "bash -lc 'conda activate $CONDA_ENV_NAME && export CUDA_VISIBLE_DEVICES=${ACTIVE_GPU} && torchrun --standalone --nproc_per_node=${N_PROC} -m client.train --config \"client/config/openwebtext_gpt.yaml\" --rpc_worker_rank 1 --rpc_master_addr=${RPC_MASTER_ADDR} --rpc_master_port ${RPC_MASTER_PORT} --save_on_sync  2> c1.out'"

# pane 3: gpu resource monitor
tmux split-window -v -t "$SESSION_NAME:0.0" \
  "bash -lc 'nvitop'"

# attach to the session
tmux select-layout -t $SESSION_NAME tiled
tmux attach -t "$SESSION_NAME"