# shellcheck shell=bash
# Q10 (P3) - hybrid LoRA text generation (lora_phase_iters 5: after every sync 5 big steps train the
# adapters, then the backbone until the next sync), GPT-2 124M from HF weights, character-level
# shakespeare; 1 PS (CPU) + 2 clients on one card, sync every 10 big steps, 2 rounds. gpu profile.
# Runs on refactor-phase2 (ADAPTATION_METHOD=hybrid_lora). The original implementation at
# snapshot/2026-10-08/vis-hybrid-lora has another CLI and layout (python train.py --local_rank, flat
# config with global_sync_iters, parameter_server.py at the root) and is not covered by this file.
# Check: syncs completed; client 0 logged >= SCN_ROUNDS LoRA phases and LLM phases.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
P3_METHOD=hybrid_lora
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_gpt2_shakespeare.yaml
SCN_YAML=(log_interval=1 hybrid_lora.lora_phase_iters=5)
SCN_NOTE="P3 Q10: hybrid LoRA text-gen, lora_phase_iters 5, ADAPTATION_METHOD=hybrid_lora"
scn_prepare() { gdlt_link_shakespeare; }
scn_check() {
    local log=$OUT/logs/client0.log n_lora n_llm ok=1 msg=""
    n_lora=$(grep -ac "Hybrid LoRA phase: lora" "$log" 2>/dev/null)
    n_llm=$(grep -ac "Hybrid LoRA phase: llm" "$log" 2>/dev/null)
    if (( ${n_lora:-0} < SCN_ROUNDS || ${n_llm:-0} < SCN_ROUNDS )); then
        ok=0; msg="client0: ${n_lora:-0} lora phases, ${n_llm:-0} llm phases (expected >= $SCN_ROUNDS each)"
    fi
    p3_check "$ok" "$msg" "\"phases_client0\": {\"lora\": ${n_lora:-0}, \"llm\": ${n_llm:-0}}"
}
