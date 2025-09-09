CONDA_ENV_NAME := kevin_e2e
ACTIVE_GPU     := 0
PS_IP_ADDR     := 3.144.8.229
RPC_MASTER_PORT := 4249
NUM_WORKERS    := 2

CONDA_BASE := $(shell conda info --base)
CONDA_SH   := $(CONDA_BASE)/etc/profile.d/conda.sh

HL_SESSION_NAME   ?= ww_demo_hybrid_lora

.PHONY: run_hybrid_lora_edge

run_hybrid_lora_edge_rank_0:
	. $(CONDA_SH) && conda activate $(CONDA_ENV_NAME) && \
	export OMP_NUM_THREADS=4 && \
	python train.py \
	  --local_rank ${ACTIVE_GPU} \
	  --rpc_master_addr ${PS_IP_ADDR} \
	  --rpc_master_port ${RPC_MASTER_PORT} \
	  --rpc_num_workers ${NUM_WORKERS} \
	  --rpc_worker_rank 0 \
	  --config config/question_answering.yaml

run_hybrid_lora_edge_rank_1:
	. $(CONDA_SH) && conda activate $(CONDA_ENV_NAME) && \
	export OMP_NUM_THREADS=4 && \
	python train.py \
	  --local_rank ${ACTIVE_GPU} \
	  --rpc_master_addr ${PS_IP_ADDR} \
	  --rpc_master_port ${RPC_MASTER_PORT} \
	  --rpc_num_workers ${NUM_WORKERS} \
	  --rpc_worker_rank 1 \
	  --config config/question_answering.yaml

run_hybrid_lora_ps_server:
	python3 parameter_server.py --rpc_master_port ${RPC_MASTER_PORT} --rpc_num_workers ${NUM_WORKERS}

tmux3_hybrid_lora:
	- tmux has-session -t "$(HL_SESSION_NAME)" 2>/dev/null && tmux kill-session -t "$(HL_SESSION_NAME)" || true
	tmux new-session -d -s "$(HL_SESSION_NAME)"
	tmux split-window -h -t "$(HL_SESSION_NAME):0.0"
	tmux split-window -h -t "$(HL_SESSION_NAME):0.0"
	tmux select-layout -t "$(HL_SESSION_NAME):0" even-vertical  # equal widths
	tmux send-keys -t "$(HL_SESSION_NAME):0.0" "bash -lc 'echo \"[Pane 0] ready\"; exec bash -i'" C-m
	tmux send-keys -t "$(HL_SESSION_NAME):0.1" "bash -lc 'echo \"[Pane 1] ready\"; ssh E2E-PS || true; exec bash -i'" C-m
	tmux send-keys -t "$(HL_SESSION_NAME):0.2" "bash -lc 'echo \"[Pane 2] ready\"; ssh E2E-India || true; exec bash -i'" C-m
	tmux attach -t "$(HL_SESSION_NAME)"
