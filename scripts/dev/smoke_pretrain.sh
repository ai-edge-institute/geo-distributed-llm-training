#!/bin/bash
# smoke_pretrain.sh
#
# Testing the pretraining stack (openwebtext_llama) in a single tmux
# session: one PS pane and one pane per client, built by the Makefile
# target test_local_pipeline_begin (this script checks its arguments and
# the environment, then calls it).
#
# Visualization / InfluxDB upload is left disabled (the default).
#
# Usage:
#   ./smoke_pretrain.sh [session] [num_clients] [cuda_device] [port] [conda_env]
#
# All args are positional with defaults. Pass "" to keep a default while
# overriding a later arg, e.g.:
#   ./smoke_pretrain.sh "" 1 cuda:0

set -euo pipefail

# --- Help ----------------------------------------------------------------
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    # Print the header comment block (lines starting with '# ' after the
    # shebang), stripping the leading '# '. Robust against future edits:
    # no hard-coded line numbers.
    awk 'NR == 1 { next }
         /^#/    { sub(/^# ?/, ""); print; next }
                 { exit }' "$0"
    exit 0
fi

# --- Args with defaults --------------------------------------------------
SESSION="${1:-prob3-test-pretraining}"
NUM_CLIENTS="${2:-1}"
CUDA_DEV_RAW="${3:-cuda:1}"
PORT="${4:-18042}"
CONDA_ENV="${5:-e2e_main}"

# "" on a positional means "use default" — respect that.
[[ -z "$SESSION"      ]] && SESSION="prob3-test-pretraining"
[[ -z "$NUM_CLIENTS"  ]] && NUM_CLIENTS=1
[[ -z "$CUDA_DEV_RAW" ]] && CUDA_DEV_RAW="cuda:1"
[[ -z "$PORT"         ]] && PORT=18042
[[ -z "$CONDA_ENV"    ]] && CONDA_ENV="e2e_main"

# Strip "cuda:" prefix so we can pass a bare index via CUDA_VISIBLE_DEVICES.
CUDA_DEV="${CUDA_DEV_RAW#cuda:}"

# --- Validation (fail before we touch tmux) ------------------------------
if ! [[ "$NUM_CLIENTS" =~ ^[0-9]+$ ]] || (( NUM_CLIENTS < 1 )); then
    echo "error: num_clients must be a positive integer (got '$NUM_CLIENTS')" >&2
    exit 1
fi

if ! [[ "$CUDA_DEV" =~ ^[0-9]+$ ]]; then
    echo "error: cuda_device must be 'cuda:N' or a bare integer index (got '$CUDA_DEV_RAW')" >&2
    exit 1
fi

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
    echo "error: port must be an integer in 1..65535 (got '$PORT')" >&2
    exit 1
fi

# Resolve project root. readlink -f handles symlink invocation; the trailing
# /../.. hops from scripts/dev/ up to the repo root.
PROJECT_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
CONFIG_PATH="client/config/openwebtext_llama.yaml"

if [[ ! -f "$PROJECT_ROOT/$CONFIG_PATH" ]]; then
    echo "error: expected config at $PROJECT_ROOT/$CONFIG_PATH" >&2
    exit 1
fi

command -v tmux  >/dev/null || { echo "error: tmux not on PATH"  >&2; exit 1; }
command -v conda >/dev/null || { echo "error: conda not on PATH" >&2; exit 1; }

# Verify the conda env actually exists — fail early with the list available,
# rather than letting each pane's `conda activate` fail one by one.
if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "error: conda env '$CONDA_ENV' not found. available envs:" >&2
    conda env list >&2
    exit 1
fi

# Warn (not error) if pretraining data hasn't been prepared yet. Someone
# might be running on a shared filesystem where the .bin lives elsewhere,
# so we don't abort.
DATA_DIR="$PROJECT_ROOT/client/data/openwebtext_llama"
if [[ ! -f "$DATA_DIR/train.bin" ]]; then
    echo "warning: $DATA_DIR/train.bin missing — run 'python $DATA_DIR/prepare.py' first if this isn't expected" >&2
fi

# --- Existing-session prompt --------------------------------------------
prompt_yes_no() {
    local prompt="$1"
    [[ -t 0 ]] || return 2     # stdin not a tty → caller treats as error
    local reply
    printf '%s' "$prompt"
    read -r reply || return 1
    case "$reply" in
        y|Y|yes|YES) return 0 ;;
        *)           return 1 ;;
    esac
}

if tmux has-session -t "$SESSION" 2>/dev/null; then
    msg="tmux session '$SESSION' already exists. kill it and continue? [y/N] "
    if prompt_yes_no "$msg"; then
        tmux kill-session -t "$SESSION"
        echo "killed '$SESSION'; continuing."
    else
        rc=$?
        if (( rc == 2 )); then
            echo "error: tmux session '$SESSION' already exists and stdin is not a tty." >&2
            echo "       kill it manually: tmux kill-session -t $SESSION" >&2
        else
            echo "aborted."
        fi
        exit 1
    fi
fi

# --- Launch: the Makefile's tmux demo with this script's values ----------
# PS on the CPU (sync every 30 s), NUM_CLIENTS LLaMA clients under torchrun on card CUDA_DEV, no telemetry,
# no --save_on_sync; layout and pane commands: `make test_local_pipeline_begin` (Makefile).
exec make -C "$PROJECT_ROOT" test_local_pipeline_begin \
    TEST_TMUX_SESSION="$SESSION" SITE_CONDA_ENV="$CONDA_ENV" SITE_CUDA_ID="$CUDA_DEV" PPORT="$PORT" \
    DEMO_CONFIG="$CONFIG_PATH" DEMO_CLIENTS="$NUM_CLIENTS" DEMO_PS_SYNC=30 DEMO_CLIENT_ARGS= \
    GDLT_INFLUX_URL= GDLT_RUN_NAME=
