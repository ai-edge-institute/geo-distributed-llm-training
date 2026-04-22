#!/bin/bash
# smoke_pretrain.sh
#
# Testing the pretraining stack (openwebtext_llama) in a single tmux
# session. Example layout:
#
#   +-------------+--------------+
#   |             |  Client 0    |
#   |     PS      +--------------+
#   |             |  Client 1    |
#   +-------------+--------------+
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

# Resolve project root. readlink -f handles the case where this script is
# invoked via a symlink (e.g., ~/bin/smoke_pretrain.sh → …/e2e3a_main/…).
PROJECT_ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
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

CONDA_SH="$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh"
if [[ ! -f "$CONDA_SH" ]]; then
    echo "error: conda shell hook not found at $CONDA_SH" >&2
    exit 1
fi

# --- Command templates ---------------------------------------------------
# Each pane first runs PRELUDE to cd + activate conda, then the main command.
# Separating the two lets Ctrl-C drop you into an activated shell for a
# quick rerun, rather than killing the whole pane.
PRELUDE="cd '$PROJECT_ROOT' && source '$CONDA_SH' && conda activate '$CONDA_ENV'"

# PS runs on CPU (Gloo backend). Empty CUDA_VISIBLE_DEVICES makes the
# no-GPU intent explicit and keeps the PS process from grabbing a device.
PS_CMD="CUDA_VISIBLE_DEVICES= python -m server.parameter_server --rpc_master_port $PORT --rpc_num_workers $NUM_CLIENTS --sync_interval 30"

# Build each client command as a single line (no backslash continuations)
# so tmux send-keys sends one atomic line and shell history shows it verbatim.
client_cmd() {
    local rank=$1
    printf '%s ' \
        "CUDA_VISIBLE_DEVICES=$CUDA_DEV" \
        "torchrun --standalone --nproc_per_node=1" \
        "-m client.train" \
        "--config $CONFIG_PATH" \
        "--rpc_master_addr localhost" \
        "--rpc_master_port $PORT" \
        "--rpc_worker_rank $rank" \
        "--rpc_num_workers $NUM_CLIENTS"
}

# --- Build tmux layout ---------------------------------------------------
# Strategy: start with one pane (PS). Split horizontally once to open the
# right column (first client). For each additional client, split the most
# recent right-column pane vertically. Capture every pane's stable ID via
# `-P -F '#{pane_id}'` so we don't have to guess pane numbers. Modern tmux
# auto-resizes to the attaching client, so we don't hard-code -x/-y.

tmux new-session -d -s "$SESSION" -c "$PROJECT_ROOT"

# From here until the final `tmux attach`, any failure should clean up the
# half-built session so the user doesn't have to hunt for it.
cleanup_session() { tmux kill-session -t "$SESSION" 2>/dev/null || true; }
trap cleanup_session ERR

PS_PANE=$(tmux list-panes -t "$SESSION:0" -F '#{pane_id}' | head -n1)

CLIENT_PANES=()
first=$(tmux split-window -h -P -F '#{pane_id}' -t "$PS_PANE" -c "$PROJECT_ROOT")
CLIENT_PANES+=("$first")
for ((i = 1; i < NUM_CLIENTS; i++)); do
    # Portable "last element" reference — negative indexing needs bash 4.3+.
    prev="${CLIENT_PANES[$((${#CLIENT_PANES[@]} - 1))]}"
    next=$(tmux split-window -v -P -F '#{pane_id}' -t "$prev" -c "$PROJECT_ROOT")
    CLIENT_PANES+=("$next")
done

# Main-vertical layout: PS on the left, clients stacked on the right. Left
# pane is slightly narrower than the right column so long client tracebacks
# stay readable. main-pane-width with a % suffix needs tmux ≥ 3.0; older
# versions silently fall back to the default (about 50/50).
tmux set-window-option -t "$SESSION:0" main-pane-width '45%' 2>/dev/null || true
tmux select-layout    -t "$SESSION:0" main-vertical >/dev/null

# --- Send commands -------------------------------------------------------
launch_in_pane() {
    local pane="$1" banner="$2" cmd="$3"
    tmux send-keys -t "$pane" "$PRELUDE" C-m
    tmux send-keys -t "$pane" "echo '$banner'" C-m
    tmux send-keys -t "$pane" "$cmd" C-m
}

launch_in_pane "$PS_PANE" "[PS] launching on port $PORT, $NUM_CLIENTS worker(s)" "$PS_CMD"

for i in "${!CLIENT_PANES[@]}"; do
    pane="${CLIENT_PANES[$i]}"
    rank=$i
    launch_in_pane "$pane" "[Client $rank] connecting to localhost:$PORT" "$(client_cmd "$rank")"
done

# Everything succeeded; don't clean up the session on normal exit / detach.
trap - ERR

# --- Summary + attach ----------------------------------------------------
cat <<EOF

tmux session '$SESSION' launched:
  1 PS pane (left)                on port $PORT   (CPU, no CUDA)
  $NUM_CLIENTS client pane(s) (right, stacked)    ranks 0..$((NUM_CLIENTS - 1))

config:        $CONFIG_PATH
cuda:          $CUDA_DEV_RAW   (clients use CUDA_VISIBLE_DEVICES=$CUDA_DEV)
conda env:     $CONDA_ENV
visualization: disabled (no --enable_stats_upload)

detach:  Ctrl-b d
kill:    tmux kill-session -t $SESSION
EOF

tmux attach -t "$SESSION"
