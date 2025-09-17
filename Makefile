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

# Local configs - please modify!
LOCAL_CONDA_ENV="kevin_pretrain"
LOCAL_CUDA_ID="0" # only affects OSU

# Default configs
PPORT    ?= 4262
PWORKERS ?= 2
PSYNC    ?= 1200
E2E3A_INFLUX_URL="http://18.191.233.196:8086"
RPC_MASTER_ADDR="3.14.15.139"

# Other configs - mainly for testing purposes
TEST_TMUX_SESSION="ww_pretraining"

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

.PHONY: help start_ps start_client_osu test_local_pipeline_begin test_local_pipeline_end

help:
	@echo "Common operations for pretraining demo"
	@echo "--------------------------------------"
	@echo "Targets:"
	@echo "  help                      - Show this help message"
	@echo "  start_ps                  - Start the parameter server"
	@echo "  start_client_osu          - Start a client (OSU site settings)"
	@echo "  start_client_utaustin     - Start a client (UT-Austin site settings)"
	@echo "  test_local_pipeline_begin - Launch tmux: PS + client + nvitop, then attach"
	@echo "  test_local_pipeline_end   - Kill the tmux session for testing"
	@echo
	@echo "Variables (override on CLI):"
	@echo "  PPORT=<int>             (PS port)                default: $(PPORT)"
	@echo "  PWORKERS=<int>          (PS num workers)         default: $(PWORKERS)"
	@echo "  PSYNC=<int>             (PS sync interval, sec)  default: $(PSYNC)"
	@echo "  LOCAL_CONDA_ENV=<name>  (conda env name)         default: $(LOCAL_CONDA_ENV)"
	@echo "  LOCAL_CUDA_ID=<ids>     (CUDA_VISIBLE_DEVICES)   default: $(LOCAL_CUDA_ID)"
	@echo "      Note: variable LOCAL_CUDA_ID only affects OSU."
	@echo "  RPC_MASTER_ADDR=<host>  (RPC master addr)        default: $(RPC_MASTER_ADDR)"
	@echo "  E2E3A_INFLUX_URL=<url>  (Influx endpoint)        default: $(E2E3A_INFLUX_URL)"
	@echo "  TEST_TMUX_SESSION=<nm>  (tmux session name)      default: $(TEST_TMUX_SESSION)"
	@echo
	@echo "Examples:"
	@echo "  make start_ps PPORT=4262 PWORKERS=2 PSYNC=1200 LOCAL_CONDA_ENV=base"
	@echo "  make start_client_osu PPORT=4262 LOCAL_CONDA_ENV=kevin_pretrain LOCAL_CUDA_ID=0 RPC_MASTER_ADDR=3.14.15.139 E2E3A_INFLUX_URL=http://18.191.139.121:8086"
	@echo "  make start_client_utaustin PPORT=4262 LOCAL_CONDA_ENV=e2e RPC_MASTER_ADDR=3.14.15.139 E2E3A_INFLUX_URL=http://18.191.139.121:8086"

start_ps_old:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting parameter server with config:"
	@echo "  PPORT     = $(PPORT)"
	@echo "  PWORKERS  = $(PWORKERS)"
	@echo "  PSYNC     = $(PSYNC) [Unit: seconds]"
	@echo "--------------------------------------------------"
	bash -lc '\
		eval "$$(conda shell.bash hook)" && \
		conda activate $(LOCAL_CONDA_ENV) && \
		python -m server.parameter_server \
			--rpc_master_port $(PPORT) \
			--rpc_num_workers $(PWORKERS) \
			--sync_interval $(PSYNC)'

start_ps_0:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting parameter server rank 0 with config:"
	@echo "  PPORT     = $(PPORT)"
	@echo "  PWORKERS  = $(PWORKERS)"
	@echo "  PSYNC     = $(PSYNC) [Unit: seconds]"
	@echo "--------------------------------------------------"
	bash -lc '\
		eval "$$(conda shell.bash hook)" && \
		conda activate $(LOCAL_CONDA_ENV) && \
		python -m server.parameter_server \
			--rpc_master_port 60001 \
			--rpc_num_workers 1 \
			--sync_interval 1200 \
			--ps_rank 0 \
			--num_ps 2 \
			--ps_sync_interval 3 \
			--dist_master_addr localhost \
			--dist_master_port 39500 \
			--log_folder ps_logs_rank0 \
			--payload_compression on \
			--quantization_mode minmax_uint16 \
			--huffman_coding off

start_ps_1:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting parameter server rank 1 with config:"
	@echo "  PPORT     = $(PPORT)"
	@echo "  PWORKERS  = $(PWORKERS)"
	@echo "  PSYNC     = $(PSYNC) [Unit: seconds]"
	@echo "--------------------------------------------------"
	bash -lc '\
		eval "$$(conda shell.bash hook)" && \
		conda activate $(LOCAL_CONDA_ENV) && \
		python -m server.parameter_server \
			--rpc_master_port 60002 \
			--rpc_num_workers 1 \
			--sync_interval 1200 \
			--ps_rank 1 \
			--num_ps 2 \
			--ps_sync_interval 3 \
			--dist_master_addr localhost \
			--dist_master_port 39500 \
			--log_folder ps_logs_rank1 \
			--payload_compression on \
			--quantization_mode minmax_uint16 \
			--huffman_coding off

start_client_osu:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from OSU with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  LOCAL_CONDA_ENV  = $(LOCAL_CONDA_ENV)"
	@echo "  LOCAL_CUDA_ID    = $(LOCAL_CUDA_ID)"
	@echo "--------------------------------------------------"
	bash -lc '\
		if [[ -n "$(LOCAL_CONDA_ENV)" ]]; then \
			eval "$$(conda shell.bash hook)"; \
			conda activate "$(LOCAL_CONDA_ENV)"; \
		fi && \
		export NUM_GPUS=1 \
		       RPC_MASTER_ADDR="$(RPC_MASTER_ADDR)" \
		       CUDA_VISIBLE_DEVICES="$(LOCAL_CUDA_ID)" \
		       RPC_MASTER_PORT="$(PPORT)" \
		       E2E3A_INFLUX_URL="$(E2E3A_INFLUX_URL)" \
		       E2E3A_INFLUX_ORG="aiedge" \
		       E2E3A_INFLUX_TOKEN="e2e3a_token"; \
		echo "Running with $$NUM_GPUS GPUs"; \
		torchrun --standalone --nproc_per_node="$$NUM_GPUS" \
		  -m client.train \
		  --config "client/config/openwebtext_llama.yaml" \
		  --rpc_worker_rank "0" \
		  --rpc_master_addr="$$RPC_MASTER_ADDR" \
		  --rpc_master_port="$$RPC_MASTER_PORT" \
		  --save_on_sync \
	'

start_client_utaustin:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from UT-Austin with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  LOCAL_CONDA_ENV  = $(LOCAL_CONDA_ENV)"
	@echo "--------------------------------------------------"
	bash -lc '\
		if [[ -n "$(LOCAL_CONDA_ENV)" ]]; then \
			eval "$$(conda shell.bash hook)"; \
			conda activate "$(LOCAL_CONDA_ENV)"; \
		fi && \
		export NUM_GPUS=4 \
		       RPC_MASTER_ADDR="$(RPC_MASTER_ADDR)" \
		       RPC_MASTER_PORT="$(PPORT)" \
		       E2E3A_INFLUX_URL="$(E2E3A_INFLUX_URL)" \
		       E2E3A_INFLUX_ORG="aiedge" \
		       E2E3A_INFLUX_TOKEN="e2e3a_token"; \
		echo "Running with $$NUM_GPUS GPUs"; \
		torchrun --standalone --nproc_per_node="$$NUM_GPUS" \
		  -m client.train \
		  --config "client/config/openwebtext_llama.yaml" \
		  --rpc_worker_rank "1" \
		  --rpc_master_addr="$$RPC_MASTER_ADDR" \
		  --rpc_master_port="$$RPC_MASTER_PORT" \
	'

test_local_pipeline_begin:
	@echo "--------------------------------------------------"
	@echo "[Test] config:"
	@echo "  TEST_TMUX_SESSION = $(TEST_TMUX_SESSION)"
	@echo "  LOCAL_CONDA_ENV   = $(LOCAL_CONDA_ENV)"
	@echo "  LOCAL_CUDA_ID     = $(LOCAL_CUDA_ID)"
	@echo "--------------------------------------------------"
	@echo "Starting local tmux session: $(TEST_TMUX_SESSION)"
	@tmux has-session -t $(TEST_TMUX_SESSION) 2>/dev/null && { \
		echo "Killing existing tmux session: $(TEST_TMUX_SESSION)"; \
		tmux kill-session -t "$(TEST_TMUX_SESSION)"; \
	} || true
	tmux new-session -d -s "$(TEST_TMUX_SESSION)"

	# pane 0: start the parameter server
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'conda activate $(LOCAL_CONDA_ENV) && python -m server.parameter_server --rpc_master_port $(PPORT) --rpc_num_workers 1 --sync_interval 30'" C-m

	# pane 1: worker-0
	@tmux split-window -h -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'conda activate $(LOCAL_CONDA_ENV) && export E2E3A_INFLUX_URL=$(E2E3A_INFLUX_URL) && export CUDA_VISIBLE_DEVICES=$(LOCAL_CUDA_ID) && \
	  torchrun --standalone --nproc_per_node=1 -m client.train --config \"client/config/openwebtext_gpt.yaml\" --rpc_worker_rank 0 --rpc_master_addr=localhost --rpc_master_port=$(PPORT) --save_on_sync; \
	  echo \"[Worker-0 exited. Press Enter to close.]\"; \
	  exec bash -i'"

	# pane 2: gpu resource monitor
	@tmux split-window -v -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'nvitop'"

	# layout + attach
	@tmux select-layout -t "$(TEST_TMUX_SESSION)" tiled
	@tmux attach -t "$(TEST_TMUX_SESSION)"

test_local_pipeline_end:
	tmux kill-session -t "$(TEST_TMUX_SESSION)"

test_local_pipeline_mps_begin:
	@echo "--------------------------------------------------"
	@echo "[Test] config:"
	@echo "  TEST_TMUX_SESSION = $(TEST_TMUX_SESSION)"
	@echo "  LOCAL_CONDA_ENV   = $(LOCAL_CONDA_ENV)"
	@echo "  LOCAL_CUDA_ID     = $(LOCAL_CUDA_ID)"
	@echo "--------------------------------------------------"
	@echo "Starting local tmux session: $(TEST_TMUX_SESSION)"
	@tmux has-session -t $(TEST_TMUX_SESSION) 2>/dev/null && { \
		echo "Killing existing tmux session: $(TEST_TMUX_SESSION)"; \
		tmux kill-session -t "$(TEST_TMUX_SESSION)"; \
	} || true
	tmux new-session -d -s "$(TEST_TMUX_SESSION)"
		@tmux split-window -h  -t "$(TEST_TMUX_SESSION):0.0"
	
	@tmux split-window -v  -t "$(TEST_TMUX_SESSION):0.0"
	@tmux split-window -v  -t "$(TEST_TMUX_SESSION):0.1"
	@tmux select-layout -t "$(TEST_TMUX_SESSION)" tiled

	# (optional) remain-on-exit so panes stay open after completion
	@tmux set -t "$(TEST_TMUX_SESSION)" remain-on-exit on

	# pane 0
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'conda init && conda activate $(LOCAL_CONDA_ENV) && \
	  bash scripts/test_ps0.sh; \
	  echo; echo \"[pane0 exited] Press Enter to close.\"; exec bash -i'" C-m

	# pane 1
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.1" \
	  "bash -lc 'conda init && conda activate $(LOCAL_CONDA_ENV) && \
	  bash scripts/test_ps1.sh \
	  echo; echo \"[pane1 exited] Press Enter to close.\"; exec bash -i'" C-m

	# pane 2
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.2" \
	  "bash -lc 'conda init && conda activate $(LOCAL_CONDA_ENV) && \
	  sleep 5 && \
	  bash scripts/test_client0.sh; \
	  echo; echo \"[pane2 exited] Press Enter to close.\"; exec bash -i'" C-m

	# pane 3
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.3" \
	  "bash -lc 'conda init && conda activate $(LOCAL_CONDA_ENV) && \
	  sleep 5 && \
	  bash scripts/test_client1.sh; \
	  echo; echo \"[pane3 exited] Press Enter to close.\"; exec bash -i'" C-m

	@tmux attach -t "$(TEST_TMUX_SESSION)"

test_local_inference:
	CUDA_VISIBLE_DEVICES=1 python -m client.sample_llama \
	  --checkpoint "out_llama/best-21999-0-3.0014.pt" \
	  --prompt "Once upon a time"

locate_best_ckpt:
	@best_file=$$(ls out_llama/best-*.pt 2>/dev/null \
	  | awk -F'-' '{sub(/\.pt$$/,"",$$NF); printf "%s\t%s\n", $$0, $$NF}' \
	  | sort -k2,2g \
	  | head -n1 \
	  | cut -f1); \
	if [ -n "$$best_file" ]; then \
	  echo "$$best_file"; \
	else \
	  echo "No best-* files found." >&2; exit 1; \
	fi
