# shellcheck shell=bash
# X3 (P4) - fault recovery on the finetuning paradigm: the E8a set-up (LoRA, GPT2ForQuestionAnswering, full
# SQuAD v1.1, 1 PS + 2 clients on two cards, torchrun nproc 1 = FSDP + PEFT, bf16; _p3_e8.sh) with 3 rounds of
# 25 big steps. Client 1 is killed (SIGKILL to its process tree) at the first step line after its round-1 sync
# (the sync checkpoint is written before that line) and relaunched with --restore_from_failure
# --max_sync_rounds 2. The finetuning PS holds the round until both workers sent (sync mode), so the relaunch
# restores version 1. gpu profile, E tier (state_stats.json); first golden at a1eed26 (golden/refactor-merged).
# Check (checks.py recovery --ps-restore-log no): victim relaunched, restored version 1, restored model ==
# the model client 0 loaded at version 1 (state_stats, max |d| 0), 3 PS rounds of 2 workers; the finetuning
# PS does not log restore sends (GetLatestModelState is silent), so the restore is taken from the client
# trace only. Plus: no traceback, 3 sync lines for client 0 and 2 for the relaunch.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e8.sh"
P3_METHOD=lora
SCN_ROUNDS=3
SCN_BUDGET=3000
SCN_NOTE="P4 X3: E8a with client 1 killed after round 1 and restored, 3 rounds"
VICTIM=1
scn_after_launch() {
    gdlt_wait_after "client$VICTIM" "Time taken to load model parameters" "| step " 1800 || return 1
    gdlt_log "X3: killing client$VICTIM after round 1"
    echo "$(date -u +%FT%TZ) SIGKILL client$VICTIM after round 1" >> "$OUT/logs/fault.log"
    gdlt_stop "client$VICTIM" KILL
    gdlt_launch_client "$VICTIM" 1 --restore_from_failure --max_sync_rounds $((SCN_ROUNDS - 1))
}
scn_check() {
    local log n want msg=""
    p3_stop_sink
    for log in client0:3 "client$VICTIM-r1:2"; do
        want=${log#*:}; log=${log%:*}
        n=$(grep -ac "Synchronized with parameter server" "$OUT/logs/$log.log" 2>/dev/null)
        [[ "${n:-0}" == "$want" ]] || { msg+="$log: ${n:-0} sync lines, expected $want; "; }
    done
    for log in "$OUT"/logs/client0.log "$OUT/logs/client$VICTIM-r1.log"; do
        grep -aq "Traceback" "$log" 2>/dev/null && { msg+="$(basename "$log"): traceback; "; }
    done
    "$GDLT_PY" "$(dirname "$P3_SCN_DIR")/checks.py" recovery "$OUT" --rounds "$SCN_ROUNDS" --victim "$VICTIM" \
        --ps-restore-log no --extra-problems "$msg"
}
