# shellcheck shell=bash
# Q14 - hybrid LoRA resumed from a sync checkpoint (issue #56, F14 and F54): GPT-2 124M (HF weights), text
# generation on shakespeare_char, 1 PS (CPU) + 1 client on one card, sync every 10 big steps, lora_phase_iters 5
# (every round: 5 big steps of the LoRA phase, then 5 of the LLM phase), LoRA dropout 0. Phase A runs 4 rounds with
# --save_on_sync; its sync checkpoint of round 2 (version 2, written after iteration 19) is copied as ckpt.pt into
# phase B's run directory; the PS is replaced by a fresh one; phase B (client0-r1) resumes with init_from: resume and
# runs 2 rounds: it continues with iteration 20 in the LoRA phase, with both optimizers of phase A.
# Check (checks.py resume_equiv): phase B resumed at 20 (the sync checkpoint's iteration + 1), restored both
# optimizers, and its step losses and syncs equal phase A's at the same iterations (gpu profile, 1e-5).
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
P3_METHOD=hybrid_lora
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_gpt2_shakespeare.yaml
SCN_CLIENTS=1
SCN_SYNC_INTERVAL=10
SCN_ROUNDS=4
# a mapping replaces the `adaptation=hybrid_lora` the finetuning config generator sets: LoRA dropout 0 (the dropout
# masks depend on the random state, which a checkpoint does not hold)
SCN_YAML=(log_interval=1 hybrid_lora.lora_phase_iters=5 "adaptation={method: hybrid_lora, lora_dropout: 0.0}")
RESUME_VERSION=2
RESUME_FROM=20
RESUME_ROUNDS=2
SCN_BUDGET=900
SCN_NOTE="hybrid LoRA: phase A 4 rounds; phase B init_from: resume from phase A's sync checkpoint of version 2, 2 rounds"
scn_prepare() { gdlt_link_shakespeare; }
scn_after_launch() {
    local pid=${PIDS[client0]} t0 src rel cmd
    t0=$(date +%s)
    while gdlt_alive "$pid"; do
        (( $(date +%s) - t0 > 600 )) && { gdlt_log "Q14: phase A still running after 600 s"; return 1; }
        sleep 1
    done
    wait "$pid"; EXIT[client0]=$?
    gdlt_log "Q14: phase A (client0) exited ${EXIT[client0]}"
    (( EXIT[client0] == 0 )) || return 1
    src=$(find "$OUT/work/c0" -path '*/ckpt/rank0/*' -name "sync-model_version-$RESUME_VERSION-iter-*.pt" | head -1)
    [[ -f "$src" ]] || { gdlt_log "Q14: phase A wrote no sync checkpoint of version $RESUME_VERSION"; return 1; }
    rel=$(dirname "${src#"$OUT/work/c0/"}")/ckpt.pt
    gdlt_make_config "$OUT/work/c0r1" 0 init_from=resume > /dev/null || return 1
    mkdir -p "$(dirname "$OUT/work/c0r1/$rel")"
    cp "$src" "$OUT/work/c0r1/$rel"
    gdlt_log "Q14: copied $(basename "$src") as $rel into the work directory of phase B"
    gdlt_stop ps0 TERM
    mkdir -p "$OUT/work/ps1"
    cmd=$(scn_ps_cmd 0)
    gdlt_start ps1 "" "${cmd//$OUT\/work\/ps0\//$OUT/work/ps1/}"
    PIDS[ps0]=${PIDS[ps1]}
    t0=$(date +%s)
    until ss -Htln "sport = :${PS_PORTS[0]}" | grep -q .; do
        gdlt_alive "${PIDS[ps1]}" || { gdlt_log "Q14: ps1 exited before listening"; return 1; }
        (( $(date +%s) - t0 > 120 )) && { gdlt_log "Q14: ps1 not listening after 120 s"; return 1; }
        sleep 1
    done
    gdlt_log "Q14: ps1 listening on ${PS_PORTS[0]}; starting phase B"
    gdlt_launch_client 0 1 --max_sync_rounds "$RESUME_ROUNDS"
}
scn_check() {
    p3_stop_sink
    "$GDLT_PY" "$H/checks.py" resume_equiv "$OUT" --client 0 --from-iter "$RESUME_FROM" --abs 1e-5 \
        --log "Resumed both hybrid LoRA optimizers"
}
