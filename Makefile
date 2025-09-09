CONDA_ENV_NAME := kevin_e2e
ACTIVE_GPU     := 0
PS_IP_ADDR     := 3.144.8.229
RPC_MASTER_PORT := 4249
NUM_WORKERS    := 2

CONDA_BASE := $(shell conda info --base)
CONDA_SH   := $(CONDA_BASE)/etc/profile.d/conda.sh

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