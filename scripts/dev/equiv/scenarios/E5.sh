# shellcheck shell=bash
# E5 - fault recovery at E1 scale: GPT-2 124M, 1 PS + 1 client (torchrun nproc 2, two cards), 3 rounds of
# 8 big steps. The client is killed after round 1 (first step line after the round-1 sync, i.e. after
# its sync checkpoint is written) and relaunched with --restore_from_failure --max_sync_rounds 2.
# fsdp profile + the recovery check (on state_stats.json unless --keep-state).
source "$(dirname "${BASH_SOURCE[0]}")/_e_gpt2.sh"
SCN_PROFILE=fsdp
SCN_GPUS=2
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=2
SCN_SYNC_INTERVAL=8
SCN_ROUNDS=3
SCN_BUDGET=3000
VICTIM=0
scn_after_launch() {
    gdlt_wait_after "client$VICTIM" "Time taken to load model parameters" "| step " 1800 || return 1
    gdlt_log "E5: killing client$VICTIM after round 1"
    echo "$(date -u +%FT%TZ) SIGKILL client$VICTIM after round 1" >> "$OUT/logs/fault.log"
    gdlt_stop "client$VICTIM" KILL
    gdlt_launch_client "$VICTIM" 1 --restore_from_failure --max_sync_rounds $((SCN_ROUNDS - 1))
}
scn_check() { "$GDLT_PY" "$H/checks.py" recovery "$OUT" --rounds "$SCN_ROUNDS" --victim "$VICTIM"; }
