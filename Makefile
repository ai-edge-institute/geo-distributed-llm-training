############################### Notes ###############################
# Common operations for the pretraining demo (from vis-main, tag pretraining_y2025_v1.0).
#
#   - view all available commands: make help
#   - site settings (conda env, hosts, ports, InfluxDB): copy sites.env.example to sites.env
#     and edit it, or override on the command line (make start_ps PPORT=4262 ...)
#   - telemetry (docs/telemetry.md): the client upload is on when GDLT_INFLUX_URL is set (flag
#     --enable_stats_upload); the PS upload when GDLT_RUN_NAME is set (the run tag of PS and clients)
#   - before dataset prep.: export HF_HOME=<your HF cache>
#####################################################################

############################## Configs ##############################

.SHELLFLAGS := -eu -o pipefail -c
SHELL := bash
.DEFAULT_GOAL := help

# Site settings (git-ignored); see sites.env.example
-include sites.env

SITE_CONDA_ENV        ?= e2e_main
SITE_CUDA_ID          ?= 0
SITE_PS_ADDR          ?= localhost
SITE_PS_PORT          ?= 4262
SITE_PS_WORKERS       ?= 2
SITE_PS_SYNC_SECONDS  ?= 1200
GDLT_INFLUX_URL    ?=
GDLT_INFLUX_ORG    ?= aiedge
GDLT_INFLUX_TOKEN  ?=
GDLT_INFLUX_BUCKET ?= gdlt_backbone
GDLT_RUN_NAME      ?=

# Short names used by the 2025 demo targets
PPORT    ?= $(SITE_PS_PORT)
PWORKERS ?= $(SITE_PS_WORKERS)
PSYNC    ?= $(SITE_PS_SYNC_SECONDS)

# Other configs - mainly for testing purposes
TEST_TMUX_SESSION ?= gdlt_pretraining

# Environment of every client target (the scripts read these names)
INFLUX_ENV = GDLT_INFLUX_URL="$(GDLT_INFLUX_URL)" GDLT_INFLUX_ORG="$(GDLT_INFLUX_ORG)" \
	GDLT_INFLUX_TOKEN="$(GDLT_INFLUX_TOKEN)" GDLT_INFLUX_BUCKET="$(GDLT_INFLUX_BUCKET)" GDLT_RUN_NAME="$(GDLT_RUN_NAME)"
CLIENT_ENV = SITE_CUDA_ID="$(SITE_CUDA_ID)" SITE_PS_PORT="$(PPORT)" $(INFLUX_ENV)

CONDA_ACTIVATE = if [[ -n "$(SITE_CONDA_ENV)" ]]; then eval "$$(conda shell.bash hook)"; conda activate "$(SITE_CONDA_ENV)"; fi

STATS_FLAG = $(if $(GDLT_INFLUX_URL),--enable_stats_upload$(if $(GDLT_RUN_NAME), --run_name $(GDLT_RUN_NAME),),)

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

.PHONY: help start_ps start_client_osu start_client_utaustin test_local_pipeline_begin test_local_pipeline_end

help:
	@echo "Common operations for pretraining demo"
	@echo "--------------------------------------"
	@echo "Targets:"
	@echo "  help                      - Show this help message"
	@echo "  start_ps                  - Start the parameter server (scripts/ps/run_ps.sh)"
	@echo "  start_client_osu          - Start a client, OSU site settings (scripts/pretrain/run_llama_osu.sh)"
	@echo "  start_client_utaustin     - Start a client, UT-Austin site settings (scripts/pretrain/run_llama_utaustin.sh)"
	@echo "  test_local_pipeline_begin - Launch tmux: PS + client + nvitop, then attach"
	@echo "  test_local_pipeline_end   - Kill the tmux session for testing"
	@echo
	@echo "Variables (sites.env or command line):"
	@echo "  PPORT=<int>             (PS port)                current: $(PPORT)"
	@echo "  PWORKERS=<int>          (PS num workers)         current: $(PWORKERS)"
	@echo "  PSYNC=<int>             (PS sync interval, sec)  current: $(PSYNC)"
	@echo "  SITE_CONDA_ENV=<name>   (conda env name)         current: $(SITE_CONDA_ENV)"
	@echo "  SITE_CUDA_ID=<ids>      (CUDA_VISIBLE_DEVICES)   current: $(SITE_CUDA_ID)"
	@echo "      Note: SITE_CUDA_ID applies to OSU; UT-Austin uses all cards unless it is set in sites.env."
	@echo "  SITE_PS_ADDR=<host>     (PS host)                current: $(SITE_PS_ADDR)"
	@echo "  GDLT_INFLUX_URL=<url>   (InfluxDB; empty = off)  current: $(GDLT_INFLUX_URL)"
	@echo "  GDLT_INFLUX_BUCKET=<b>  (InfluxDB bucket)        current: $(GDLT_INFLUX_BUCKET)"
	@echo "  GDLT_RUN_NAME=<tag>     (run tag; PS upload on)  current: $(GDLT_RUN_NAME)"
	@echo "  TEST_TMUX_SESSION=<nm>  (tmux session name)      current: $(TEST_TMUX_SESSION)"
	@echo
	@echo "Examples:"
	@echo "  make start_ps PPORT=4262 PWORKERS=2 PSYNC=1200 SITE_CONDA_ENV=base"
	@echo "  make start_client_osu PPORT=4262 SITE_CUDA_ID=0 SITE_PS_ADDR=<ps-host> GDLT_INFLUX_URL=http://<influx-host>:8086 GDLT_RUN_NAME=<tag>"
	@echo "  make start_client_utaustin PPORT=4262 SITE_PS_ADDR=<ps-host>"

start_ps:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting parameter server with config:"
	@echo "  PPORT     = $(PPORT)"
	@echo "  PWORKERS  = $(PWORKERS)"
	@echo "  PSYNC     = $(PSYNC) [Unit: seconds]"
	@echo "--------------------------------------------------"
	bash -lc '$(CONDA_ACTIVATE) && $(INFLUX_ENV) scripts/ps/run_ps.sh $(PWORKERS) $(PSYNC) $(PPORT)'

start_client_osu:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from OSU with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  SITE_CONDA_ENV   = $(SITE_CONDA_ENV)"
	@echo "  SITE_CUDA_ID     = $(SITE_CUDA_ID)"
	@echo "--------------------------------------------------"
	bash -lc '$(CONDA_ACTIVATE) && $(CLIENT_ENV) scripts/pretrain/run_llama_osu.sh 1 "$(SITE_PS_ADDR)"'

start_client_utaustin:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from UT-Austin with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  SITE_CONDA_ENV   = $(SITE_CONDA_ENV)"
	@echo "--------------------------------------------------"
	bash -lc '$(CONDA_ACTIVATE) && $(CLIENT_ENV) SITE_CUDA_ID= scripts/pretrain/run_llama_utaustin.sh 4 "$(SITE_PS_ADDR)"'

test_local_pipeline_begin:
	@echo "--------------------------------------------------"
	@echo "[Test] config:"
	@echo "  TEST_TMUX_SESSION = $(TEST_TMUX_SESSION)"
	@echo "  SITE_CONDA_ENV    = $(SITE_CONDA_ENV)"
	@echo "  SITE_CUDA_ID      = $(SITE_CUDA_ID)"
	@echo "--------------------------------------------------"
	@echo "Starting local tmux session: $(TEST_TMUX_SESSION)"
	@tmux has-session -t $(TEST_TMUX_SESSION) 2>/dev/null && { \
		echo "Killing existing tmux session: $(TEST_TMUX_SESSION)"; \
		tmux kill-session -t "$(TEST_TMUX_SESSION)"; \
	} || true
	tmux new-session -d -s "$(TEST_TMUX_SESSION)"

	# pane 0: start the parameter server
	@tmux send-keys -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'conda activate $(SITE_CONDA_ENV) && GDLT_INFLUX_URL=$(GDLT_INFLUX_URL) GDLT_INFLUX_ORG=$(GDLT_INFLUX_ORG) GDLT_INFLUX_TOKEN=$(GDLT_INFLUX_TOKEN) GDLT_INFLUX_BUCKET=$(GDLT_INFLUX_BUCKET) GDLT_RUN_NAME=$(GDLT_RUN_NAME) scripts/ps/run_ps.sh 1 30 $(PPORT)'" C-m

	# pane 1: worker-0
	@tmux split-window -h -t "$(TEST_TMUX_SESSION):0.0" \
	  "bash -lc 'conda activate $(SITE_CONDA_ENV) && export CUDA_VISIBLE_DEVICES=$(SITE_CUDA_ID) GDLT_INFLUX_URL=$(GDLT_INFLUX_URL) GDLT_INFLUX_ORG=$(GDLT_INFLUX_ORG) GDLT_INFLUX_TOKEN=$(GDLT_INFLUX_TOKEN) GDLT_INFLUX_BUCKET=$(GDLT_INFLUX_BUCKET) && \
	  torchrun --standalone --nproc_per_node=1 -m client.main --config \"client/config/openwebtext_gpt.yaml\" --rpc_worker_rank 0 --rpc_master_addr=localhost --rpc_master_port=$(PPORT) --save_on_sync $(STATS_FLAG); \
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
