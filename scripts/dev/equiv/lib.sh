# shellcheck shell=bash
# lib.sh - defaults and helpers of the equivalence harness. Sourced by run.sh, driver.sh,
# finish.sh and the scenario files; never executed directly.
#
# Defaults describe a `main`-style ref (11eff39 = the pre-consolidation main, baseline-harness, refactor-phase1*):
# `python -m client.train` (or `client.main` when present), `python -m server.parameter_server`,
# step-based sync. A scenario may override any scn_* function after this file is sourced.
#
# Machine settings (harness root, interpreter, Hugging Face cache, prepared data; docs/validation.md "Harness
# environment"): a variable set in the environment wins; else the git-ignored file local.env (KEY=value lines, see
# local.env.example) sets it; else the neutral default below applies. The file is $GDLT_LOCAL_ENV when that is set,
# else local.env next to this file, else scripts/dev/equiv/local.env of the clone's main worktree, so the agent and
# ref worktrees of one clone can share the main worktree's file.

GDLT_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GDLT_REPO=$(git -C "$GDLT_HERE" rev-parse --show-toplevel 2>/dev/null) || GDLT_REPO=$(cd "$GDLT_HERE/../../.." && pwd)
# main worktree of the clone: the parent of the common .git directory (the repository itself for a plain clone)
GDLT_MAIN_REPO=$(git -C "$GDLT_HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) \
    && GDLT_MAIN_REPO=$(dirname "$GDLT_MAIN_REPO") || GDLT_MAIN_REPO=$GDLT_REPO

# gdlt_load_local_env <file>: export the GDLT_* variables the file sets (it is read by bash in a subshell, so a
# value may use $HOME or an earlier line); a variable that is already set keeps its value.
gdlt_load_local_env() {
    local kv k
    while IFS= read -r -d '' kv; do
        k=${kv%%=*}
        [[ -n "${!k+x}" ]] || export "${kv?}"
    done < <(set -a; source "$1" > /dev/null; for k in ${!GDLT_@}; do printf '%s=%s\0' "$k" "${!k}"; done)
}
for GDLT_LOCAL_ENV_FILE in "${GDLT_LOCAL_ENV:-}" "$GDLT_HERE/local.env" "$GDLT_MAIN_REPO/scripts/dev/equiv/local.env"; do
    [[ -n "$GDLT_LOCAL_ENV_FILE" && -f "$GDLT_LOCAL_ENV_FILE" ]] && { gdlt_load_local_env "$GDLT_LOCAL_ENV_FILE"; break; }
    GDLT_LOCAL_ENV_FILE=""
done

: "${GDLT_P:=$(dirname "$GDLT_MAIN_REPO")}"   # harness root: bin/heavy, bin/gpu_idle, worktrees/, validation/
: "${GDLT_C:=$GDLT_MAIN_REPO}"              # the clone: refs are resolved and ref worktrees added there
: "${GDLT_W:=$GDLT_P/worktrees}"            # ref worktrees ($GDLT_W/ref-<ref>)
: "${GDLT_V:=$GDLT_P/validation}"           # goldens, candidates, locks, prepared data
: "${GDLT_PY:=python}"                      # interpreter of the trainers and the harness tools
: "${GDLT_HF_HOME:=${HF_HOME:-$HOME/.cache/huggingface}}"
# Prepared data (linked into ref worktrees, never copied)
: "${GDLT_DATA_SHAKESPEARE:=$GDLT_V/data/shakespeare_char}"
: "${GDLT_DATA_OWT_LLAMA:=$GDLT_V/data/openwebtext_llama}"
: "${GDLT_DATA_OWT_GPT:=$GDLT_V/data/openwebtext_gpt}"

# ---------------------------------------------------------------- scenario defaults
scn_defaults() {
    SCN_PROFILE=gpu            # cpu | gpu | fsdp | feature (comparator profile)
    SCN_TIER=""                # Q | E (default: first letter of the scenario ID)
    SCN_GPUS=1                 # cards needed (0 = CPU only)
    SCN_PS=1                   # number of parameter servers
    SCN_CLIENTS=1              # number of clients (RPC workers over all PSs)
    SCN_NPROC=0                # torchrun processes per client (0 = plain python, no torchrun)
    SCN_CONFIG=client/config/shakespear_char.yaml
    SCN_CONFIGS=()             # optional per-client YAML paths (index = client rank); default SCN_CONFIG
    SCN_YAML=()                # overrides for the generated YAML: key=value, dotted keys allowed
    SCN_SYNC_INTERVAL=5        # big steps between syncs (--sync_interval, sync mode)
    SCN_ROUNDS=3               # --max_sync_rounds
    SCN_PS_SYNC_INTERVAL=1     # multi-PS all-reduce every N rounds
    SCN_SAVE_ON_SYNC=1         # pass --save_on_sync
    SCN_BUDGET=900             # seconds from launch to forced stop
    SCN_PS_ARGS=""             # extra PS arguments
    SCN_CLIENT_ARGS=""         # extra client arguments
    SCN_ENV=""                 # extra environment, e.g. "FOO=1 BAR=2" (exported to every process)
    SCN_DATALOADER_WORKERS=8   # informational: hard-coded in client/train.py of main, client/tasks/pretrain_task.py from T1.2 (recorded in meta.json)
    SCN_NOTE=""                # one line recorded in meta.json / summary.md
}

# ---------------------------------------------------------------- small helpers
gdlt_log() { echo "[$(basename "${0:-harness}") $(date -u +%H:%M:%S)] $*"; }
gdlt_die() { gdlt_log "error: $*" >&2; exit 2; }

# The ref's entry modules (run from the ref worktree $WT)
gdlt_client_module() { if [[ -f "$WT/client/main.py" ]]; then echo client.main; else echo client.train; fi; }
gdlt_client_file()   { if [[ -f "$WT/client/main.py" ]]; then echo "$WT/client/main.py"; else echo "$WT/client/train.py"; fi; }
gdlt_ps_module()     { if [[ -f "$WT/server/main.py" ]]; then echo server.main; else echo server.parameter_server; fi; }

# Does the ref's client entry point accept the CLI flag $1 (seed, deterministic, runs_root)?
# run.sh asks the entry point for --help once (gdlt_probe_flags) and records SUPPORTS in run.env.
gdlt_probe_flags() {
    local help f out=""
    help=$(cd "$WT" && CUDA_VISIBLE_DEVICES="" timeout 300 "$GDLT_PY" -m "$(gdlt_client_module)" --help 2>/dev/null)
    printf '%s\n' "$help" > "$OUT/logs/client_help.txt"
    for f in seed deterministic runs_root; do grep -Eq -- "--$f([^a-z_]|$)" <<< "$help" && out+=" $f"; done
    echo "${out# }"
}
gdlt_supports() { [[ " ${SUPPORTS:-} " == *" $1 "* ]]; }

gdlt_seed_flags() {
    local f=""
    gdlt_supports seed && f+=" --seed $SEED"
    gdlt_supports deterministic && f+=" --deterministic"
    echo "$f"
}

# Topology: client r talks to PS (r % SCN_PS) with RPC rank (r / SCN_PS)
gdlt_ps_of()        { echo $(( $1 % SCN_PS )); }
gdlt_rank_on_ps()   { echo $(( $1 / SCN_PS )); }
gdlt_workers_on_ps() { local k=$1 n=0 r; for ((r = 0; r < SCN_CLIENTS; r++)); do (( r % SCN_PS == k )) && n=$((n + 1)); done; echo $n; }

# Cards of client r (comma list; empty for CPU). CARDS is the array of physical indices.
gdlt_cards_of() {
    local r=$1 n=${#CARDS[@]}
    (( SCN_GPUS == 0 || n == 0 )) && { echo ""; return; }
    if (( SCN_NPROC > 1 )); then
        local out=() i
        for ((i = 0; i < SCN_NPROC; i++)); do out+=("${CARDS[$(( (r * SCN_NPROC + i) % n ))]}"); done
        (IFS=,; echo "${out[*]}")
    else
        echo "${CARDS[$(( r % n ))]}"
    fi
}

# Free TCP port, reserved under $GDLT_V/locks/ports/<port>/ until finish.sh releases it
gdlt_unreserve() {   # gdlt_unreserve <port>: drop the reservation directory of one port
    local d="${GDLT_V:?}/locks/ports/${1:?}"
    rm -f "${d:?}/owner"; rmdir "${d:?}" 2>/dev/null || true
}
gdlt_alloc_port() {
    local d=$GDLT_V/locks/ports p i owner
    mkdir -p "$d"
    for ((i = 0; i < 300; i++)); do
        p=$(( 20000 + RANDOM % 25000 ))
        if [[ -d "$d/$p" ]]; then   # reclaim the reservation of a finished run
            owner=$(cat "$d/$p/owner" 2>/dev/null || true)
            if [[ -n "$owner" && -f "$owner/run.exit" ]]; then gdlt_unreserve "$p"; fi
        fi
        ss -Htln "sport = :$p" 2>/dev/null | grep -q . && continue
        mkdir "$d/$p" 2>/dev/null || continue
        echo "$OUT" > "$d/$p/owner"
        echo "$p"; return 0
    done
    return 1
}
gdlt_release_ports() {
    local p
    for p in "$@"; do
        [[ "$(cat "$GDLT_V/locks/ports/$p/owner" 2>/dev/null)" == "$OUT" ]] && gdlt_unreserve "$p"
    done
    return 0
}

# Link a prepared file into the ref worktree. Never overwrites a regular file.
gdlt_link() {
    local src=$1 dst=$2
    [[ -e "$src" ]] || gdlt_die "data source missing: $src"
    mkdir -p "$(dirname "$dst")"
    if [[ -L "$dst" ]]; then ln -sfn "$src" "$dst"
    elif [[ -e "$dst" ]]; then gdlt_log "keeping existing regular file $dst (not a link)"
    else ln -s "$src" "$dst"; fi
}
gdlt_link_shakespeare() {
    local f
    for f in train.bin val.bin meta.pkl; do gdlt_link "$GDLT_DATA_SHAKESPEARE/$f" "$WT/client/data/shakespeare_char/$f"; done
}
# gdlt_link_owt_gpt [dataset-dir-name]: GPT-2-token OpenWebText bins (18 GB) into client/data/<name>/
gdlt_link_owt_gpt() {
    local name=${1:-openwebtext_gpt} f
    for f in train.bin val.bin; do gdlt_link "$GDLT_DATA_OWT_GPT/$f" "$WT/client/data/$name/$f"; done
}
gdlt_link_owt_llama() {
    local f
    for f in train.bin val.bin; do gdlt_link "$GDLT_DATA_OWT_LLAMA/$f" "$WT/client/data/openwebtext_llama/$f"; done
}

# gdlt_make_config <dir> <rank>: <dir>/config.yaml from the ref's YAML with outputs redirected into <dir>.
# Refs with run directories (T1.1b: --runs_root; log_dir and model.out_dir are refused there) keep the
# YAML's run_name and get --runs_root <dir>/runs from scn_client_cmd; older refs get log_dir and
# model.out_dir pointing into <dir>.
gdlt_make_config() {
    local dir=$1 r=$2; shift 2
    local src=${SCN_CONFIGS[$r]:-$SCN_CONFIG} paths=()
    gdlt_supports runs_root || paths=("log_dir=$dir/logs" "model.out_dir=$dir/out")
    mkdir -p "$dir"
    CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/cfgtool.py" "$WT/$src" "$dir/config.yaml" \
        "${paths[@]}" "${SCN_YAML[@]}" "$@"
}

# ---------------------------------------------------------------- default commands
# scn_ps_cmd <k>: command line of PS k (run from $WT with CUDA_VISIBLE_DEVICES="")
scn_ps_cmd() {
    local k=$1
    local a="$GDLT_PY -m $(gdlt_ps_module) --rpc_master_port ${PS_PORTS[$k]} --rpc_num_workers $(gdlt_workers_on_ps "$k") --sync_interval 60 --log_folder $OUT/work/ps$k/ps_logs"
    if (( SCN_PS > 1 )); then
        a+=" --ps_rank $k --num_ps $SCN_PS --ps_sync_interval $SCN_PS_SYNC_INTERVAL --dist_master_addr localhost --dist_master_port $DIST_PORT"
    fi
    echo "$a $SCN_PS_ARGS"
}

# scn_client_cmd <r> <workdir> [extra args]: command line of client r (config in <workdir>/config.yaml)
scn_client_cmd() {
    local r=$1 wd=$2; shift 2
    local mod pre k extra=""
    mod=$(gdlt_client_module)
    pre="$GDLT_PY -m $mod"
    (( SCN_NPROC > 0 )) && pre="$GDLT_PY -m torch.distributed.run --standalone --nproc_per_node=$SCN_NPROC -m $mod"
    k=$(gdlt_ps_of "$r")
    (( SCN_SAVE_ON_SYNC )) && extra+=" --save_on_sync"
    gdlt_supports runs_root && extra+=" --runs_root $wd/runs"
    echo "$pre --config $wd/config.yaml --rpc_master_addr localhost --rpc_master_port ${PS_PORTS[$k]} --rpc_worker_rank $(gdlt_rank_on_ps "$r") --rpc_num_workers $(gdlt_workers_on_ps "$k") --sync_mode sync --sync_interval $SCN_SYNC_INTERVAL --max_sync_rounds $SCN_ROUNDS$extra$(gdlt_seed_flags) $SCN_CLIENT_ARGS $*"
}

# ---------------------------------------------------------------- driver-side process helpers
# (used by driver.sh and by scenario hooks such as scn_after_launch; they run in the driver shell)
declare -gA PIDS EXIT CUR

gdlt_alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null) || return 1; [[ -n "$s" && $s != Z* ]]; }

# gdlt_start <name> <cuda-visible-devices> <command...>: start in its own session, log to logs/<name>.log
gdlt_start() {
    local name=$1 cvd=$2; shift 2
    local cmd="$*"
    printf '%s\t%s\t%s\n' "$name" "${cvd:-<none>}" "$cmd" >> "$OUT/logs/commands.tsv"
    CUDA_VISIBLE_DEVICES="$cvd" setsid bash -c "exec $cmd" > "$OUT/logs/$name.log" 2>&1 < /dev/null &
    PIDS[$name]=$!
    echo "${PIDS[$name]}" > "$OUT/pids/$name.pid"
    gdlt_log "started $name pid ${PIDS[$name]} (CUDA_VISIBLE_DEVICES=${cvd:-none})"
}

# gdlt_launch_client <r> <incarnation> [extra args]: incarnation 0 = first launch
gdlt_launch_client() {
    local r=$1 inc=$2; shift 2
    local name="client$r" wd="$OUT/work/c$r"
    if (( inc > 0 )); then name="client$r-r$inc"; wd="$OUT/work/c${r}r$inc"; fi
    [[ -f "$wd/config.yaml" ]] || gdlt_make_config "$wd" "$r"
    gdlt_start "$name" "$(gdlt_cards_of "$r")" "$(scn_client_cmd "$r" "$wd" "$@")"
    CUR[$r]=$name
}

# gdlt_tree <pid>: the pid and all its descendants, from one `ps` snapshot (a ps call per process delayed the
# Q4 kill by about 0.4 s). torchrun starts every worker rank with start_new_session=True, so the ranks are
# neither in the client's process group nor in its session.
gdlt_tree() {
    ps -e -o pid=,ppid= 2>/dev/null | awk -v root="$1" '{ kids[$2] = kids[$2] " " $1 }
        END { q[1] = root; n = 1; for (i = 1; i <= n; i++) { p = q[i]; print p; k = split(kids[p], a, " "); for (j = 1; j <= k; j++) q[++n] = a[j] } }'
}

# gdlt_stop <name> [signal]: signal the process, its group and every descendant (and their groups),
# wait up to 20 s, then SIGKILL whatever is left. The tree is taken before signalling, because killed
# parents leave their children orphaned (E5 run 1: the FSDP ranks of a SIGKILLed torchrun kept training).
gdlt_stop() {
    local name=$1 sig=${2:-TERM} pid=${PIDS[$1]} i p left tree
    tree=$(gdlt_tree "$pid")
    gdlt_log "stopping $name with $sig (tree: $(echo $tree))"
    for p in $tree; do kill -s "$sig" -- "-$p" 2>/dev/null || kill -s "$sig" "$p" 2>/dev/null; done
    for ((i = 0; i < 20; i++)); do
        left=""; for p in $tree; do gdlt_alive "$p" && left+=" $p"; done
        [[ -z "$left" ]] && break; sleep 1
    done
    for p in $tree; do
        gdlt_alive "$p" && { kill -s KILL -- "-$p" 2>/dev/null || kill -s KILL "$p" 2>/dev/null; }
        # leftover members of each session (dataloader workers)
        pkill -KILL -s "$p" 2>/dev/null || true
    done
    sleep 1
    left=""; for p in $tree; do gdlt_alive "$p" && left+=" $p"; done
    [[ -n "$left" ]] && gdlt_log "warning: still alive after stopping $name:$left"
    wait "$pid" 2>/dev/null; EXIT[$name]=$?
    gdlt_log "stopped $name (exit ${EXIT[$name]})"
}

# Wait until a pattern appears in logs/<name>.log; fails if the process exits or the timeout passes
gdlt_wait_for_line() {
    local name=$1 pattern=$2 timeout=${3:-600} t0
    t0=$(date +%s)
    until grep -q -- "$pattern" "$OUT/logs/$name.log" 2>/dev/null; do
        gdlt_alive "${PIDS[$name]}" || { gdlt_log "$name exited before '$pattern'"; return 1; }
        (( $(date +%s) - t0 > timeout )) && { gdlt_log "timeout waiting for '$pattern' in $name"; return 1; }
        sleep 0.2
    done
}

# gdlt_wait_after <name> <pattern1> <pattern2> [timeout]: wait until pattern2 appears on a line after the
# first line matching pattern1 in logs/<name>.log (e.g. the first step line after a completed sync, which
# the trainer prints only after the sync checkpoint is written)
gdlt_wait_after() {
    local name=$1 p1=$2 p2=$3 timeout=${4:-600} t0
    t0=$(date +%s)
    until awk -v a="$p1" -v b="$p2" 'index($0, a) {f = 1; next} f && index($0, b) {found = 1; exit} END {exit !found}' \
            "$OUT/logs/$name.log" 2>/dev/null; do
        gdlt_alive "${PIDS[$name]}" || { gdlt_log "$name exited before '$p1' ... '$p2'"; return 1; }
        (( $(date +%s) - t0 > timeout )) && { gdlt_log "timeout waiting for '$p1' ... '$p2' in $name"; return 1; }
        sleep 0.2
    done
}

# Write check.json from a scenario check: gdlt_check_result <pass:0|1> <message> [json-values]
gdlt_check_result() {
    local ok=$1 msg=$2 vals=${3:-"{}"}
    CUDA_VISIBLE_DEVICES="" "$GDLT_PY" - "$OUT/check.json" "$ok" "$msg" "$vals" <<'PYEOF'
import json, sys
path, ok, msg, vals = sys.argv[1:5]
json.dump({"pass": ok == "1", "message": msg, "values": json.loads(vals)}, open(path, "w"), indent=1)
PYEOF
}
