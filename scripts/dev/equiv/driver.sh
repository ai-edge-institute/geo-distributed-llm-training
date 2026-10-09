#!/usr/bin/env bash
# driver.sh <out>: one harness run as one heavy job. Started by run.sh inside tmux under bin/heavy.
# Starts the PS(s), waits for their ports, starts the clients, runs scn_after_launch, waits for the
# clients to exit or the budget to expire, stops the PS(s), and writes <out>/driver.json.
set -uo pipefail
OUT=$1
# shellcheck disable=SC1091
source "$OUT/run.env"
# shellcheck source=lib.sh
source "$H/lib.sh"
scn_defaults
# shellcheck disable=SC1090
source "$SCENARIO_FILE"
[[ -n "$SCN_TIER" ]] || SCN_TIER=${SCENARIO:0:1}
export CUDA_VISIBLE_DEVICES=""
echo $$ > "$OUT/pids/driver.pid"
DRIVER_START=$(date -u +%FT%TZ)
echo "$DRIVER_START" > "$OUT/.driver_started"
log() { gdlt_log "$*"; }
TIMEOUT=0 ABORT=""

finish_json() {
    local first=1 n
    {
        printf '{"driver_start": "%s", "driver_end": "%s", "timeout": %s, "abort": "%s", "exit": {' \
            "$DRIVER_START" "$(date -u +%FT%TZ)" "$TIMEOUT" "$ABORT"
        for n in "${!EXIT[@]}"; do
            (( first )) || printf ', '; first=0
            printf '"%s": %s' "$n" "${EXIT[$n]}"
        done
        printf '}, "final_clients": {'
        first=1
        for n in "${!CUR[@]}"; do
            (( first )) || printf ', '; first=0
            printf '"%s": "%s"' "$n" "${CUR[$n]}"
        done
        printf '}}\n'
    } > "$OUT/driver.json"
}

stop_all() {
    local n
    for n in "${!PIDS[@]}"; do [[ -n "${EXIT[$n]+x}" ]] || [[ $n == ps* ]] || gdlt_stop "$n" TERM; done
    for n in "${!PIDS[@]}"; do [[ -n "${EXIT[$n]+x}" ]] || gdlt_stop "$n" TERM; done
}

cd "$WT" || { ABORT="cannot cd $WT"; finish_json; exit 3; }
if [[ "$(git -C "$WT" rev-parse HEAD)" != "$SHA" ]]; then
    ABORT="worktree $WT moved away from $SHA"; log "$ABORT"; finish_json; exit 3
fi

# ---- GPU re-check right before launch (we hold the heavy lock now)
if (( SCN_GPUS > 0 )); then
    {
        echo "# $(date -u +%FT%TZ) cards $GPUS (selection: $GPU_SELECT)"
        nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
        echo "# compute apps"
        nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    } > "$OUT/logs/gpu_check.txt" 2>&1
    busy=""
    for c in "${CARDS[@]}"; do
        line=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits -i "$c" 2>/dev/null)
        uuid=$(echo "$line" | cut -d, -f2 | tr -d ' '); mem=$(echo "$line" | cut -d, -f3 | tr -d ' '); util=$(echo "$line" | cut -d, -f4 | tr -d ' ')
        apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$uuid")
        if [[ -z "$mem" ]] || (( mem >= 2048 || util >= 10 || apps > 0 )); then busy+=" $c(mem=${mem}MiB util=${util}% apps=$apps)"; fi
    done
    if [[ -n "$busy" ]]; then
        log "cards busy at launch:$busy"
        echo "# busy at launch:$busy" >> "$OUT/logs/gpu_check.txt"
        if [[ "$GPU_SELECT" == gpu_idle* ]]; then
            log "re-selecting with gpu_idle ${#CARDS[@]} 3 60"
            if NEW=$("$GDLT_P/bin/gpu_idle" "${#CARDS[@]}" 3 60); then
                GPUS=$NEW; IFS=, read -r -a CARDS <<< "$GPUS"
                echo "# re-selected $GPUS at $(date -u +%FT%TZ)" >> "$OUT/logs/gpu_check.txt"
                nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/logs/gpu_check.txt" 2>&1
            else
                log "no idle window; launching on the busy cards (co-location is logged, not a stop)"
            fi
        else
            log "explicit --gpus: launching anyway (co-location is logged, not a stop)"
        fi
    fi
    echo "GPUS_USED=$GPUS" > "$OUT/gpus_used.env"
fi

# ---- environment of every process
export GDLT_SEED="$SEED" GDLT_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
       PYTHONHASHSEED=0 HF_HOME="$GDLT_HF_HOME" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       HF_HUB_CACHE="$GDLT_HF_HOME/hub" TRANSFORMERS_CACHE="$GDLT_HF_HOME/hub" TMPDIR=/tmp
for kv in $SCN_ENV; do export "${kv?}"; done
if declare -F scn_launch_env > /dev/null; then scn_launch_env || { ABORT="scn_launch_env failed"; finish_json; exit 3; }; fi
env | grep -E '^(GDLT_|CUBLAS_|OMP_|MKL_|OPENBLAS_|PYTHONHASHSEED|HF_HUB_OFFLINE|HF_HUB_CACHE|TRANSFORMERS_CACHE|TMPDIR|NCCL_|TORCH_)' | sort > "$OUT/logs/env.txt"

# ---- parameter servers
deadline=$(( $(date +%s) + BUDGET ))
for ((k = 0; k < SCN_PS; k++)); do
    mkdir -p "$OUT/work/ps$k"
    gdlt_start "ps$k" "" "$(scn_ps_cmd "$k")"
done
for ((k = 0; k < SCN_PS; k++)); do
    t0=$(date +%s)
    until ss -Htln "sport = :${PS_PORTS[$k]}" | grep -q .; do
        gdlt_alive "${PIDS[ps$k]}" || { ABORT="ps$k exited before listening"; break 2; }
        (( $(date +%s) - t0 > 120 )) && { ABORT="ps$k not listening after 120 s"; break 2; }
        sleep 1
    done
    log "ps$k listening on ${PS_PORTS[$k]}"
done
if [[ -n "$ABORT" ]]; then log "$ABORT"; stop_all; finish_json; exit 3; fi

# ---- clients
for ((r = 0; r < SCN_CLIENTS; r++)); do gdlt_launch_client "$r" 0; done

if declare -F scn_after_launch > /dev/null; then
    log "scn_after_launch"
    scn_after_launch || { ABORT="scn_after_launch failed"; log "$ABORT"; }
fi

# ---- wait for the clients
ps_dead_since=0
while [[ -z "$ABORT" ]]; do
    alive=0
    for r in "${!CUR[@]}"; do
        n=${CUR[$r]}
        [[ -n "${EXIT[$n]+x}" ]] && continue
        if gdlt_alive "${PIDS[$n]}"; then alive=1; else wait "${PIDS[$n]}"; EXIT[$n]=$?; log "$n exited ${EXIT[$n]}"; fi
    done
    (( alive )) || break
    if (( $(date +%s) >= deadline )); then TIMEOUT=1; log "budget of $BUDGET s expired"; break; fi
    for ((k = 0; k < SCN_PS; k++)); do
        if ! gdlt_alive "${PIDS[ps$k]}"; then
            (( ps_dead_since )) || { ps_dead_since=$(date +%s); log "ps$k died while clients run"; }
        fi
    done
    if (( ps_dead_since && $(date +%s) - ps_dead_since > 60 )); then ABORT="a PS died; clients stopped 60 s later"; break; fi
    sleep 2
done
[[ -n "$ABORT" ]] && log "$ABORT"
stop_all
finish_json
log "driver done"
