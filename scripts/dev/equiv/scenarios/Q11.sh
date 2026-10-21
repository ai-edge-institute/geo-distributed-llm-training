# shellcheck shell=bash
# Q11 - resume (issue #36): baby GPT-2 pretraining, 1 PS (CPU) + 1 client on one card, gpu profile.
# Phase A trains 2 rounds (sync every 5 big steps = 20 iterations; eval and a regular checkpoint every 10
# iterations, always_save_checkpoint) and exits by --max_sync_rounds; its last regular checkpoint, written at
# the top of iteration 39, is ckpt.pt. The PS is then replaced by a fresh one (a running PS accepts the
# initial model only once), and phase B (client0-r1) starts with init_from: resume and runs 2 more rounds.
# Phase B has its own work directory, so that the harness keeps the two incarnations' logs apart; the run
# directory is the same (run_name shakespear_char) and phase A's ckpt.pt is copied into it before the start.
# Check (checks.py resume): phase B logs "Resumed from .../ckpt.pt: iteration k" with k = phase A's latest
# regular checkpoint (39), its first step is k, no evaluation at k, its syncs stay on phase A's schedule
# (iterations 39 and 59), no sync checkpoint of the initial model; ckpt.pt == the latest named checkpoint.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=2
SCN_YAML=(device=cuda log_interval=1 eval_interval=10 eval_iters=5 max_checkpoints=2 max_sync_checkpoints=100
          always_save_checkpoint=true)
RESUME_ROUNDS=2
SCN_NOTE="phase A 2 rounds, fresh PS, phase B init_from: resume 2 rounds"
scn_after_launch() {
    local pid=${PIDS[client0]} t0 src rel cmd
    t0=$(date +%s)
    while gdlt_alive "$pid"; do
        (( $(date +%s) - t0 > 600 )) && { gdlt_log "Q11: phase A still running after 600 s"; return 1; }
        sleep 1
    done
    wait "$pid"; EXIT[client0]=$?
    gdlt_log "Q11: phase A (client0) exited ${EXIT[client0]}"
    (( EXIT[client0] == 0 )) || return 1
    src=$(find "$OUT/work/c0" -path '*/ckpt/rank0/ckpt.pt' | head -1)
    [[ -f "$src" ]] || { gdlt_log "Q11: phase A wrote no ckpt.pt"; return 1; }
    rel=${src#"$OUT/work/c0/"}
    gdlt_make_config "$OUT/work/c0r1" 0 init_from=resume > /dev/null || return 1
    mkdir -p "$(dirname "$OUT/work/c0r1/$rel")"
    cp "$src" "$OUT/work/c0r1/$rel"
    gdlt_log "Q11: copied $rel into the work directory of phase B"
    # a fresh PS on the same port: ps1 (own log folder); the driver watches it in place of ps0
    gdlt_stop ps0 TERM
    mkdir -p "$OUT/work/ps1"
    cmd=$(scn_ps_cmd 0)
    gdlt_start ps1 "" "${cmd//$OUT\/work\/ps0\//$OUT/work/ps1/}"
    PIDS[ps0]=${PIDS[ps1]}
    t0=$(date +%s)
    until ss -Htln "sport = :${PS_PORTS[0]}" | grep -q .; do
        gdlt_alive "${PIDS[ps1]}" || { gdlt_log "Q11: ps1 exited before listening"; return 1; }
        (( $(date +%s) - t0 > 120 )) && { gdlt_log "Q11: ps1 not listening after 120 s"; return 1; }
        sleep 1
    done
    gdlt_log "Q11: ps1 listening on ${PS_PORTS[0]}; starting phase B"
    gdlt_launch_client 0 1 --max_sync_rounds "$RESUME_ROUNDS"
}
scn_check() { "$GDLT_PY" "$H/checks.py" resume "$OUT" --client 0 --rounds "$RESUME_ROUNDS"; }
