# shellcheck shell=bash
# E10 - init_from: resume under FSDP (issue #56, F12): baby GPT-2 pretraining, 1 PS (CPU) + 1 client under torchrun
# --nproc_per_node 2 on two cards, dropout 0. Phase A runs 4 rounds uninterrupted (sync every 5 big steps = 10
# iterations; eval and a regular checkpoint every 10 iterations, always_save_checkpoint, max_checkpoints 10); its
# regular checkpoint of iteration 19 (written at the top of 19, with the full FSDP optimizer state) is copied as
# ckpt.pt into phase B's run directory; the PS is replaced by a fresh one; phase B (client0-r1, torchrun nproc 2)
# resumes with init_from: resume and runs 3 rounds (iterations 19-39).
# Check (checks.py resume_equiv): phase B resumed at 19, its step losses, evals and syncs equal phase A's at the same
# iterations within the fsdp tolerance (1e-3 relative), and it logged that every rank took its shard of the full
# optimizer state. (Before the fix every rank loaded rank 0's shard; probe D3a.)
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=fsdp
SCN_TIER=E
SCN_GPUS=2
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=2
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=4
SCN_YAML=(device=cuda log_interval=1 eval_interval=10 eval_iters=5 max_checkpoints=10 max_sync_checkpoints=100
          always_save_checkpoint=true model.dropout=0.0)
RESUME_FROM=19
RESUME_ROUNDS=3
SCN_BUDGET=1200
SCN_NOTE="FSDP nproc 2: phase A 4 rounds; phase B init_from: resume from phase A's checkpoint of iteration 19, 3 rounds"
scn_after_launch() {
    local pid=${PIDS[client0]} t0 src rel cmd
    t0=$(date +%s)
    while gdlt_alive "$pid"; do
        (( $(date +%s) - t0 > 900 )) && { gdlt_log "E10: phase A still running after 900 s"; return 1; }
        sleep 1
    done
    wait "$pid"; EXIT[client0]=$?
    gdlt_log "E10: phase A (client0) exited ${EXIT[client0]}"
    (( EXIT[client0] == 0 )) || return 1
    src=$(find "$OUT/work/c0" -path '*/ckpt/rank0/*' \( -name "best-$RESUME_FROM-*.pt" -o -name "$RESUME_FROM-*.pt" \) | head -1)
    [[ -f "$src" ]] || { gdlt_log "E10: phase A wrote no checkpoint of iteration $RESUME_FROM"; return 1; }
    rel=$(dirname "${src#"$OUT/work/c0/"}")/ckpt.pt
    gdlt_make_config "$OUT/work/c0r1" 0 init_from=resume > /dev/null || return 1
    mkdir -p "$(dirname "$OUT/work/c0r1/$rel")"
    cp "$src" "$OUT/work/c0r1/$rel"
    gdlt_log "E10: copied $(basename "$src") as $rel into the work directory of phase B"
    gdlt_stop ps0 TERM
    mkdir -p "$OUT/work/ps1"
    cmd=$(scn_ps_cmd 0)
    gdlt_start ps1 "" "${cmd//$OUT\/work\/ps0\//$OUT/work/ps1/}"
    PIDS[ps0]=${PIDS[ps1]}
    t0=$(date +%s)
    until ss -Htln "sport = :${PS_PORTS[0]}" | grep -q .; do
        gdlt_alive "${PIDS[ps1]}" || { gdlt_log "E10: ps1 exited before listening"; return 1; }
        (( $(date +%s) - t0 > 120 )) && { gdlt_log "E10: ps1 not listening after 120 s"; return 1; }
        sleep 1
    done
    gdlt_log "E10: ps1 listening on ${PS_PORTS[0]}; starting phase B"
    gdlt_launch_client 0 1 --max_sync_rounds "$RESUME_ROUNDS"
}
scn_check() {
    "$GDLT_PY" "$H/checks.py" resume_equiv "$OUT" --client 0 --from-iter "$RESUME_FROM" --rel 1e-3 \
        --log "Resumed the full FSDP optimizer state, sharded across the ranks"
}
