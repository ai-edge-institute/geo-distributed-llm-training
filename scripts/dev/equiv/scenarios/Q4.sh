# shellcheck shell=bash
# Q4 - fault recovery: 1 PS + 2 clients on one card, 3 rounds. Client 1 is killed (SIGKILL to its process
# group) right after its first completed sync (the first step line after "Time taken to load model
# parameters", i.e. after the round-1 checkpoint is written) and relaunched with --restore_from_failure
# --max_sync_rounds 2. gpu profile; the check asserts: restored version 1, restored model == the PS model
# of version 1 (as loaded by client 0), 3 rounds with 2 workers each, no outdated gradients.
# Sync interval 50 big steps (200 iterations) leaves seconds between the kill point and the round-2 send.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=50
SCN_ROUNDS=3
SCN_YAML=(device=cuda log_interval=1 eval_interval=50 eval_iters=5 max_checkpoints=2 max_sync_checkpoints=100)
VICTIM=1
scn_after_launch() {
    gdlt_wait_after "client$VICTIM" "Time taken to load model parameters" "| step " 600 || return 1
    gdlt_log "Q4: killing client$VICTIM after round 1"
    echo "$(date -u +%FT%TZ) SIGKILL client$VICTIM after round 1" >> "$OUT/logs/fault.log"
    gdlt_stop "client$VICTIM" KILL
    gdlt_launch_client "$VICTIM" 1 --restore_from_failure --max_sync_rounds $((SCN_ROUNDS - 1))
}
scn_check() { "$GDLT_PY" "$H/checks.py" recovery "$OUT" --rounds "$SCN_ROUNDS" --victim "$VICTIM"; }
