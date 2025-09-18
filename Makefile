############################### Notes ###############################
# This script wraps up common operations for pretraining demo.

# 	- view all available commands: make help
#   - before dataset prep.:
#       export HF_HOME=/research/nfs_liu_1736/william/hf_cache
#   - to disable visualization, add option --disable_stats_upload
#####################################################################

############################## Configs ##############################

.SHELLFLAGS := -eu -o pipefail -c
SHELL := bash
.DEFAULT_GOAL := help

CONDA_ENV_NAME 	:= kevin_pretrain
ACTIVE_GPU     	:= 3
PS_IP_ADDR     	:= 3.19.31.88
RPC_MASTER_PORT := 4246
NUM_WORKERS    	:= 2

CONDA_BASE := $(shell conda info --base)
CONDA_SH   := $(CONDA_BASE)/etc/profile.d/conda.sh

HL_SESSION_NAME   ?= ww_demo_hybrid_lora

############################# Utilities #############################

define REQUIRE_TMUX
	@if [ -z "$${TMUX-}" ]; then \
		echo "WARNING: $(1)"; \
		read -p "Continue anyway? (y/N): " ans; \
		if [ "$$ans" != "y" ]; then \
			echo "Aborting."; \
			exit 1; \
		fi; \
	fi
endef

############################# Commands ##############################

.PHONY: run_hybrid_lora_edge

help:
	@echo "Common operations for hybrid-lora demo"
	@echo "--------------------------------------"
	@echo "Targets:"
	@echo "  help                      - Show this help message"
	@echo "  start_ps                  - Start the parameter server"
	@echo "  start_client_osu          - Start a client (OSU site settings)"
	@echo "  start_client_utaustin     - Start a client (UT-Austin site settings)"
	@echo "  test_local_pipeline_begin - Launch tmux: PS + client + nvitop, then attach"
	@echo "  test_local_pipeline_end   - Kill the tmux session for testing"

start_client_osu:
	. $(CONDA_SH) && conda activate $(CONDA_ENV_NAME) && \
	export OMP_NUM_THREADS=4 && \
	export E2E3A_INFLUX_URL="http://18.191.233.196:8086" && \
	export E2E3A_INFLUX_ORG="aiedge" && \
	export E2E3A_INFLUX_TOKEN="e2e3a_token" && \
	python train.py \
	  --local_rank ${ACTIVE_GPU} \
	  --rpc_master_addr ${PS_IP_ADDR} \
	  --rpc_master_port ${RPC_MASTER_PORT} \
	  --rpc_num_workers ${NUM_WORKERS} \
	  --rpc_worker_rank 0 \
	  --config config/question_answering.yaml

start_client_iit:
	. $(CONDA_SH) && conda activate $(CONDA_ENV_NAME) && \
	export OMP_NUM_THREADS=4 && \
	export E2E3A_INFLUX_URL="http://18.191.233.196:8086" && \
	export E2E3A_INFLUX_ORG="aiedge" && \
	export E2E3A_INFLUX_TOKEN="e2e3a_token" && \
	python train.py \
	  --local_rank 0 \
	  --rpc_master_addr ${PS_IP_ADDR} \
	  --rpc_master_port ${RPC_MASTER_PORT} \
	  --rpc_num_workers ${NUM_WORKERS} \
	  --rpc_worker_rank 1 \
	  --config config/question_answering.yaml

start_ps:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	python3 parameter_server.py --rpc_master_port ${RPC_MASTER_PORT} --rpc_num_workers ${NUM_WORKERS}

