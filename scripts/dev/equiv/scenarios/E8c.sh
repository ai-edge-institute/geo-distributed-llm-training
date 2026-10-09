# shellcheck shell=bash
# E8c (P3 gate) - hybrid_LoRA on GPT-2 SQuAD question answering; settings in _p3_e8.sh. Check: syncs completed, client 0 logged LoRA and LLM phases.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e8.sh"
P3_METHOD=hybrid_lora
SCN_NPROC=0   # hybrid LoRA under FSDP raises NotImplementedError: single-process clients
SCN_NOTE="P3 E8c: hybrid_LoRA QA, GPT-2, full SQuAD, 2 clients on 2 cards"
SCN_YAML+=(hybrid_lora.lora_phase_iters=5)
scn_check() {
    local log=$OUT/logs/client0.log n_lora n_llm ok=1 msg=""
    n_lora=$(grep -ac "Hybrid LoRA phase: lora" "$log" 2>/dev/null)
    n_llm=$(grep -ac "Hybrid LoRA phase: llm" "$log" 2>/dev/null)
    if (( ${n_lora:-0} < SCN_ROUNDS || ${n_llm:-0} < SCN_ROUNDS )); then
        ok=0; msg="client0: ${n_lora:-0} lora phases, ${n_llm:-0} llm phases (expected >= $SCN_ROUNDS each)"
    fi
    p3_check "$ok" "$msg" "\"phases_client0\": {\"lora\": ${n_lora:-0}, \"llm\": ${n_llm:-0}}"
}
