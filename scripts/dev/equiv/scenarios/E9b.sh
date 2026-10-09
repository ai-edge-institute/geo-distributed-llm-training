# shellcheck shell=bash
# E9b (P3 gate) - RAVAN (4 heads, rank 8) on Llama-3.2-1B, text generation; settings in _p3_e9.sh.
# Check: syncs completed, PS logged "RAVAN aggregation complete".
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e9.sh"
P3_METHOD=ravan
# FSDP deferred for RAVAN on LLaMA: with the trainable tied embedding / lm_head (RAVAN leaves the non-target
# parameters trainable), use_orig_params and bf16 mixed precision, torch 2.5 FSDP fails in the first forward after an
# optimizer step ("attempting to assign a gradient with dtype 'c10::BFloat16' to a tensor with dtype 'float'",
# _flat_param.py _use_sharded_grad_views; P3b smoke validation/p3/3b/smoke2/S9b). E9b runs single-process (fp32).
SCN_NPROC=0
SCN_NOTE="P3 E9b: RAVAN text-gen, Llama-3.2-1B-Instruct single-process, shakespeare (LLaMA tokens), 2 clients on 2 cards"
scn_check() {
    local n ok=1 msg=""
    n=$(cat "$OUT"/logs/ps*.log 2>/dev/null | grep -ac "RAVAN aggregation complete - new version")
    (( ${n:-0} >= SCN_ROUNDS )) || { ok=0; msg="PS: ${n:-0} RAVAN aggregation lines < $SCN_ROUNDS"; }
    p3_check "$ok" "$msg" "\"ravan_aggregations\": ${n:-0}"
}
