#!/usr/bin/env bash
# finish.sh <out>: post-processing of a harness run (still inside the heavy job, after driver.sh).
# Copies the trainers' own log files into logs/, parses traces, collects state, runs the scenario
# check, writes meta.json, summary.md and run.exit, and releases the reserved ports.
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
[[ -f "$OUT/gpus_used.env" ]] && source "$OUT/gpus_used.env"
log() { gdlt_log "$*"; }
cd "$OUT" || exit 1

# ---- trainer log files (logger output, not stdout) -> logs/<client>.train.log
for wd in "$OUT"/work/c*; do
    [[ -d "$wd" ]] || continue
    b=$(basename "$wd")                       # c0, c1, c1r1
    name="client${b#c}"; name=${name/r/-r}    # client0, client1, client1-r1
    mapfile -t files < <(find "$wd" -name '*.log' ! -name '*gpu_utilization*' -printf '%T@ %p\n' 2>/dev/null | sort -n | cut -d' ' -f2-)
    rank0=()
    # rank 0: <model>-w<k>-r0-<stamp>-<pid>.log (deep-test fixes on), <model>-0-<stamp>.log or <model>-0.log (older refs)
    for f in "${files[@]}"; do [[ "$(basename "$f")" =~ (-r0-[0-9]{8}-[0-9]{6}-[0-9]+|-0(-[0-9]{8}-[0-9]{6})?)\.log$ ]] && rank0+=("$f"); done
    (( ${#rank0[@]} )) || rank0=("${files[@]}")
    : > "logs/$name.train.log"
    for f in "${rank0[@]}"; do cat "$f" >> "logs/$name.train.log"; done
    for f in "${files[@]}"; do
        case " ${rank0[*]} " in *" $f "*) continue ;; esac
        cp "$f" "logs/$name.$(basename "$f")"
    done
done
# PS log files: <ps-dir>/ps_logs-<port>/*.log (old refs) or <ps-dir>/ps_logs/<port>/*.log (T1.1b on)
for d in "$OUT"/work/ps*; do
    [[ -d "$d" ]] || continue
    while IFS= read -r f; do cp "$f" "logs/$(basename "$d").$(basename "$f")"; done < <(find "$d" -path '*ps_logs*' -name '*.log' -type f 2>/dev/null | sort)
done

# ---- trace, state
"$GDLT_PY" "$H/trace.py" "$OUT" || log "trace.py failed"
MODE=stats
[[ "$SCN_TIER" == Q || "$KEEP_STATE" == 1 ]] && MODE=keep
"$GDLT_PY" "$H/state.py" collect "$OUT" --mode "$MODE" || log "state.py failed"

# ---- scenario check
if declare -F scn_check > /dev/null; then
    log "scn_check"
    scn_check || { [[ -f "$OUT/check.json" ]] || gdlt_check_result 0 "scn_check returned non-zero"; }
fi

# ---- meta.json, summary.md, run.exit
"$GDLT_PY" "$H/report.py" "$OUT" \
    --profile "$SCN_PROFILE" --tier "$SCN_TIER" --gpus-used "${GPUS_USED:-$GPUS}" \
    --scn "{\"gpus\": $SCN_GPUS, \"ps\": $SCN_PS, \"clients\": $SCN_CLIENTS, \"nproc\": $SCN_NPROC, \"config\": \"$SCN_CONFIG\", \"sync_interval\": $SCN_SYNC_INTERVAL, \"rounds\": $SCN_ROUNDS, \"ps_sync_interval\": $SCN_PS_SYNC_INTERVAL, \"save_on_sync\": $SCN_SAVE_ON_SYNC, \"dataloader_workers\": $SCN_DATALOADER_WORKERS, \"note\": \"${SCN_NOTE//\"/\'}\"}" \
    --yaml "${SCN_YAML[*]:-}" || { log "report.py failed"; echo 99 > "$OUT/run.exit"; }
[[ -f "$OUT/run.exit" ]] || echo 99 > "$OUT/run.exit"
gdlt_release_ports "${PS_PORTS[@]}" "$DIST_PORT"
log "finished with exit $(cat "$OUT/run.exit")"
