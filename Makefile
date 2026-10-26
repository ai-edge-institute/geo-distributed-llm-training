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

# Local tmux demo (test_local_pipeline_begin): one PS and DEMO_CLIENTS clients on this machine. The defaults are
# the pretraining demo; scripts/dev/smoke_pretrain.sh (LLaMA pretraining) and scripts/finetune/sites/test_local.sh
# (hybrid-LoRA finetuning) call the target with their own values.
TEST_TMUX_SESSION ?= gdlt_pretraining
SITE_PYTHON       ?= python
DEMO_CONFIG       ?= client/config/openwebtext_gpt.yaml
DEMO_CLIENTS      ?= 1
DEMO_PS_SYNC      ?= 30
DEMO_PS_ARGS      ?=
DEMO_PS_ADDR      ?= localhost
DEMO_LAUNCH       ?= torchrun --standalone --nproc_per_node=1 -m
DEMO_CLIENT_ARGS  ?= --save_on_sync $(STATS_FLAG)
DEMO_RUN_SUFFIX   ?=
DEMO_ENV          ?=
DEMO_ATTACH       ?= 1

# Telemetry settings reach the scripts and the tmux panes through the environment, never through a recipe line:
# make prints recipe lines (and `make -n` all of them), and tmux send-keys would type them into a pane. The token
# must not appear in either place. `export` hands the make values (sites.env, command line) to every recipe.
export GDLT_INFLUX_URL GDLT_INFLUX_ORG GDLT_INFLUX_TOKEN GDLT_INFLUX_BUCKET GDLT_RUN_NAME
CLIENT_ENV = SITE_CUDA_ID="$(SITE_CUDA_ID)" SITE_PS_PORT="$(PPORT)"
# tmux -e options that copy the exported settings into the session of the demo (tmux >= 3.2); the shell expands
# the $$ references when the recipe runs, so neither the make output nor the panes show the values
TMUX_INFLUX_ENV = -e "GDLT_INFLUX_URL=$$GDLT_INFLUX_URL" -e "GDLT_INFLUX_ORG=$$GDLT_INFLUX_ORG" \
	-e "GDLT_INFLUX_TOKEN=$$GDLT_INFLUX_TOKEN" -e "GDLT_INFLUX_BUCKET=$$GDLT_INFLUX_BUCKET" -e "GDLT_RUN_NAME=$$GDLT_RUN_NAME"

CONDA_ACTIVATE = if [[ -n "$(SITE_CONDA_ENV)" ]]; then eval "$$(conda shell.bash hook)"; conda activate "$(SITE_CONDA_ENV)"; fi
# the same inside the single-quoted bash -lc of a tmux pane (empty SITE_CONDA_ENV: the current environment)
DEMO_ACTIVATE = $(if $(SITE_CONDA_ENV),conda activate $(SITE_CONDA_ENV) &&,)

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
	@echo "  test_local_pipeline_begin - Launch tmux: PS + DEMO_CLIENTS client(s) + nvitop, then attach (DEMO_ATTACH=0: do not)"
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
	@echo "  DEMO_CONFIG=<yaml>      (demo client config)     current: $(DEMO_CONFIG)"
	@echo "  DEMO_CLIENTS=<int>      (demo clients)           current: $(DEMO_CLIENTS)"
	@echo "  DEMO_ATTACH=<0|1>       (attach to the demo)     current: $(DEMO_ATTACH)"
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
	@bash -lc '$(CONDA_ACTIVATE) && scripts/ps/run_ps.sh $(PWORKERS) $(PSYNC) $(PPORT)'

start_client_osu:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from OSU with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  SITE_CONDA_ENV   = $(SITE_CONDA_ENV)"
	@echo "  SITE_CUDA_ID     = $(SITE_CUDA_ID)"
	@echo "--------------------------------------------------"
	@bash -lc '$(CONDA_ACTIVATE) && $(CLIENT_ENV) scripts/pretrain/run_llama_osu.sh 1 "$(SITE_PS_ADDR)"'

start_client_utaustin:
	$(call REQUIRE_TMUX,You are not inside a tmux session.)
	@echo "--------------------------------------------------"
	@echo "[Demo] Starting client from UT-Austin with config:"
	@echo "  PPORT            = $(PPORT)"
	@echo "  SITE_CONDA_ENV   = $(SITE_CONDA_ENV)"
	@echo "--------------------------------------------------"
	@bash -lc '$(CONDA_ACTIVATE) && $(CLIENT_ENV) SITE_CUDA_ID= scripts/pretrain/run_llama_utaustin.sh 4 "$(SITE_PS_ADDR)"'

test_local_pipeline_begin:
	@echo "--------------------------------------------------"
	@echo "[Test] config:"
	@echo "  TEST_TMUX_SESSION = $(TEST_TMUX_SESSION)"
	@echo "  SITE_CONDA_ENV    = $(SITE_CONDA_ENV)"
	@echo "  SITE_CUDA_ID      = $(SITE_CUDA_ID)"
	@echo "  DEMO_CONFIG       = $(DEMO_CONFIG)"
	@echo "  DEMO_CLIENTS      = $(DEMO_CLIENTS)"
	@echo "  PPORT             = $(PPORT)"
	@echo "--------------------------------------------------"
	@echo "Starting local tmux session: $(TEST_TMUX_SESSION)"
	@tmux has-session -t $(TEST_TMUX_SESSION) 2>/dev/null && { \
		echo "Killing existing tmux session: $(TEST_TMUX_SESSION)"; \
		tmux kill-session -t "$(TEST_TMUX_SESSION)"; \
	} || true
	# pane 0: the parameter server (CPU); every pane gets the telemetry settings from the session environment
	@tmux new-session -d -s "$(TEST_TMUX_SESSION)" $(TMUX_INFLUX_ENV) \
	  "bash -lc '$(DEMO_ACTIVATE) SITE_PYTHON=$(SITE_PYTHON) CUDA_VISIBLE_DEVICES= scripts/ps/run_ps.sh $(DEMO_CLIENTS) $(DEMO_PS_SYNC) $(PPORT) $(DEMO_PS_ARGS); \
	  echo \"[Parameter server exited. Press Enter to close.]\"; \
	  exec bash -i'"

	# panes 1..DEMO_CLIENTS: the clients (client r gets --run_name_suffix $(DEMO_RUN_SUFFIX)r when DEMO_RUN_SUFFIX is set)
	@for r in $$(seq 0 $$(( $(DEMO_CLIENTS) - 1 ))); do \
	  suffix=""; if [ -n "$(DEMO_RUN_SUFFIX)" ]; then suffix="--run_name_suffix $(DEMO_RUN_SUFFIX)$$r"; fi; \
	  tmux split-window -t "$(TEST_TMUX_SESSION):0" $(TMUX_INFLUX_ENV) \
	    "bash -lc '$(DEMO_ACTIVATE) export CUDA_VISIBLE_DEVICES=$(SITE_CUDA_ID) $(DEMO_ENV) && \
	    $(DEMO_LAUNCH) client.main --config \"$(DEMO_CONFIG)\" --rpc_worker_rank $$r --rpc_num_workers $(DEMO_CLIENTS) --rpc_master_addr=$(DEMO_PS_ADDR) --rpc_master_port=$(PPORT) $$suffix $(DEMO_CLIENT_ARGS); \
	    echo \"[Worker-$$r exited. Press Enter to close.]\"; \
	    exec bash -i'"; \
	  tmux select-layout -t "$(TEST_TMUX_SESSION)" tiled >/dev/null; \
	done

	# last pane: gpu resource monitor, when available
	@if command -v nvitop >/dev/null 2>&1; then tmux split-window -v -t "$(TEST_TMUX_SESSION):0.0" "bash -lc 'nvitop'" || true; fi

	# layout + attach (only from a terminal outside tmux and with DEMO_ATTACH=1; the demo runs either way)
	@tmux select-layout -t "$(TEST_TMUX_SESSION)" tiled || true
	@if [ "$(DEMO_ATTACH)" = 1 ] && [ -z "$${TMUX-}" ] && [ -t 0 ] && [ -t 1 ]; then \
	  tmux attach -t "$(TEST_TMUX_SESSION)" || true; \
	else \
	  echo "tmux session $(TEST_TMUX_SESSION) is running; attach with: tmux attach -t $(TEST_TMUX_SESSION)"; \
	fi

test_local_pipeline_end:
	tmux kill-session -t "$(TEST_TMUX_SESSION)"
