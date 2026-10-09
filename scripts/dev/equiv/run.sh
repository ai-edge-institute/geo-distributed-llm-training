#!/usr/bin/env bash
# run.sh - run one equivalence scenario against a git ref and collect a run directory.
#
# Usage:
#   scripts/dev/equiv/run.sh --scenario <ID> --ref <git-ref> --out <dir> [--seed N] [--gpus i,j,k]
#                            [--budget SEC] [--scenario-dir DIR] [--keep-state] [--detach]
#
#   --ref        any ref of the clone (branch, tag, sha, HEAD of the calling worktree); the run uses
#                the worktree $W/ref-<ref with / -> -> checked out detached at that sha (created when
#                missing). `--ref .` runs the calling worktree as it is (dirty state is recorded).
#   --out        run directory; must not exist or be empty.
#   --seed       exported as GDLT_SEED (default 4096); GDLT_DETERMINISTIC=1 is always exported.
#   --gpus       physical card indices; without it the runner waits for $P/bin/gpu_idle <SCN_GPUS>.
#   --budget     seconds from launch to forced stop (default: the scenario's SCN_BUDGET).
#   --keep-state keep E-tier checkpoints in state/ (Q-tier always keeps them).
#   --detach     return after launching; the run finishes on its own (poll <out>/run.exit).
#
# The training processes run in tmux session eq-<ID>-<name of out> under bin/heavy (box-wide lock).
# Exit code: the run's (0 = every client exited 0, no timeout, scenario check passed).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""

H="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=lib.sh
source "$H/lib.sh"

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-2}"; }

ORIG_ARGS=$(printf '%q ' "$0" "$@")
SCENARIO="" REF="" OUT="" SEED=4096 GPUS="" BUDGET="" SCN_DIR="$H/scenarios" KEEP_STATE=0 DETACH=0
while (( $# )); do
    case "$1" in
        --scenario) SCENARIO=$2; shift 2 ;;
        --ref) REF=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --budget) BUDGET=$2; shift 2 ;;
        --scenario-dir) SCN_DIR=$2; shift 2 ;;
        --keep-state) KEEP_STATE=1; shift ;;
        --detach) DETACH=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done
[[ -n "$SCENARIO" && -n "$REF" && -n "$OUT" ]] || usage
[[ "$SEED" =~ ^[0-9]+$ ]] || gdlt_die "--seed must be a non-negative integer"
SCENARIO_FILE="$(readlink -f "$SCN_DIR/$SCENARIO.sh")"
[[ -f "$SCENARIO_FILE" ]] || gdlt_die "no scenario file $SCN_DIR/$SCENARIO.sh"

# ---- the scenario
scn_defaults
# shellcheck disable=SC1090
source "$SCENARIO_FILE"
[[ -n "$SCN_TIER" ]] || SCN_TIER=${SCENARIO:0:1}
[[ -n "$BUDGET" ]] || BUDGET=$SCN_BUDGET
case "$SCN_PROFILE" in cpu|gpu|fsdp|fedavg|feature) ;; *) gdlt_die "bad SCN_PROFILE $SCN_PROFILE" ;; esac

# ---- the output directory
mkdir -p "$OUT"
OUT="$(readlink -f "$OUT")"
[[ -z "$(ls -A "$OUT")" ]] || gdlt_die "$OUT is not empty"
mkdir -p "$OUT"/{logs,trace,state,work,pids}

# ---- resolve the ref and its worktree
CALLER_TOP=$(git -C "$PWD" rev-parse --show-toplevel 2>/dev/null || true)
DIRTY=""
if [[ "$REF" == "." ]]; then
    [[ -n "$CALLER_TOP" ]] || gdlt_die "--ref . needs to run inside a worktree"
    WT=$CALLER_TOP
    SHA=$(git -C "$WT" rev-parse HEAD)
    DIRTY=$(git -C "$WT" status --porcelain --untracked-files=no | head -50)
    WT_LOCK=""
else
    RESOLVE_IN=${CALLER_TOP:-$GDLT_C}
    SHA=$(git -C "$RESOLVE_IN" rev-parse --verify --quiet "$REF^{commit}") || gdlt_die "cannot resolve ref '$REF'"
    if [[ "$REF" == HEAD || "$REF" =~ ^[0-9a-f]{7,40}$ ]]; then NAME="sha-${SHA:0:10}"; else NAME=${REF//\//-}; fi
    WT="$GDLT_W/ref-$NAME"
    WT_LOCK="$GDLT_V/locks/wt-ref-$NAME.lock"
    mkdir -p "$GDLT_V/locks"
    (
        flock -w 7200 9 || gdlt_die "worktree lock busy: $WT_LOCK"
        if [[ ! -d "$WT" ]]; then
            git -C "$GDLT_C" worktree add --detach "$WT" "$SHA" >/dev/null 2>&1 || gdlt_die "git worktree add $WT failed"
        elif [[ "$(git -C "$WT" rev-parse HEAD)" != "$SHA" ]]; then
            [[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ]] || gdlt_die "$WT has local changes"
            git -C "$WT" checkout -q --detach "$SHA" || gdlt_die "checkout $SHA in $WT failed"
        fi
    ) 9>"$WT_LOCK"
fi
SUPPORTS=$(gdlt_probe_flags)
gdlt_log "client entry point $(gdlt_client_module) accepts: ${SUPPORTS:-none of --seed/--deterministic/--runs_root}"
HARNESS_SHA=$(git -C "$H" rev-parse HEAD 2>/dev/null || echo unknown)
HARNESS_DIRTY=$(git -C "$H" status --porcelain --untracked-files=no -- . 2>/dev/null | wc -l)

# ---- GPUs (the driver re-checks them right before launch, after it holds the heavy lock)
CARDS=()
GPU_SELECT="none"
if (( SCN_GPUS > 0 )); then
    if [[ -z "$GPUS" ]]; then
        gdlt_log "waiting for $SCN_GPUS idle card(s): $GDLT_P/bin/gpu_idle $SCN_GPUS"
        GPUS=$("$GDLT_P/bin/gpu_idle" "$SCN_GPUS") || gdlt_die "gpu_idle found no idle window"
        GPU_SELECT="gpu_idle $SCN_GPUS -> $GPUS at $(date -u +%FT%TZ)"
    else
        GPU_SELECT="--gpus $GPUS (explicit)"
    fi
    IFS=, read -r -a CARDS <<< "$GPUS"
    (( ${#CARDS[@]} <= 3 )) || gdlt_die "at most three cards per run (got $GPUS)"
    (( ${#CARDS[@]} >= SCN_GPUS )) || gdlt_log "warning: scenario wants $SCN_GPUS card(s), running on ${#CARDS[@]}"
else
    GPUS=""
fi

# ---- ports
PS_PORTS=()
for ((k = 0; k < SCN_PS; k++)); do PS_PORTS+=("$(gdlt_alloc_port)") || gdlt_die "no free port"; done
DIST_PORT=$(gdlt_alloc_port) || gdlt_die "no free port"

# ---- configs and data
for ((r = 0; r < SCN_CLIENTS; r++)); do gdlt_make_config "$OUT/work/c$r" "$r" > /dev/null || gdlt_die "config generation failed"; done
if declare -F scn_prepare > /dev/null; then scn_prepare || gdlt_die "scn_prepare failed"; fi

SESSION="eq-${SCENARIO}-$(basename "$OUT")"; SESSION=${SESSION//[^A-Za-z0-9_-]/-}
tmux has-session -t "$SESSION" 2>/dev/null && SESSION="$SESSION-$$"

# ---- run.env: everything the driver and finish.sh need
{
    echo "# generated by run.sh at $(date -u +%FT%TZ)"
    declare -p H OUT SCENARIO SCENARIO_FILE REF SHA WT WT_LOCK DIRTY SUPPORTS SEED GPUS GPU_SELECT CARDS BUDGET KEEP_STATE \
        PS_PORTS DIST_PORT SESSION HARNESS_SHA HARNESS_DIRTY
    echo "START_UTC=$(date -u +%FT%TZ)"
    # telemetry settings of the caller (scenarios/_telemetry.sh); tmux does not pass the caller's environment
    for v in GDLT_INFLUX_BUCKET GDLT_RUN_TAG GDLT_SITES GDLT_PS_SITE; do
        if [[ -n "${!v:-}" ]]; then echo "export $v=$(printf '%q' "${!v}")"; fi
    done
    echo "ORIG_ARGS=$(printf '%q' "$ORIG_ARGS")"
} > "$OUT/run.env"
echo "$ORIG_ARGS" > "$OUT/logs/invocation.txt"

# ---- launch: window 0 = heavy(driver; finish), window 1 = watchdog
SHARED_LOCK=""
[[ -n "$WT_LOCK" ]] && SHARED_LOCK="flock -s -w 86400 $WT_LOCK"
tmux new-session -d -s "$SESSION" -n run \
    "$SHARED_LOCK $GDLT_P/bin/heavy bash -c 'bash $H/driver.sh $OUT >> $OUT/logs/driver.log 2>&1; bash $H/finish.sh $OUT >> $OUT/logs/finish.log 2>&1'; [ -f $OUT/run.exit ] || echo 98 > $OUT/run.exit"
tmux new-window -d -t "$SESSION" -n watchdog "bash $H/watchdog.sh $OUT >> $OUT/logs/watchdog.log 2>&1"
gdlt_log "scenario $SCENARIO ref $REF ($SHA) -> $OUT; tmux session $SESSION; budget ${BUDGET}s"

if (( DETACH )); then
    gdlt_log "detached; poll $OUT/run.exit"
    exit 0
fi
while [[ ! -f "$OUT/run.exit" ]]; do sleep 10; done
RC=$(cat "$OUT/run.exit")
[[ -f "$OUT/summary.md" ]] && sed -n '1,40p' "$OUT/summary.md"
gdlt_log "run exit $RC"
exit "$RC"
