# shellcheck shell=bash
# Q8 (P3) - LoRA on GPT2ForQuestionAnswering (HF gpt2 weights), 2 000-example SQuAD subset, eval every
# 10 big steps on 10 batches; 1 PS (CPU) + 2 clients on one card, sync every 10 big steps, 2 rounds.
# gpu profile. Check: syncs completed; on refs with the QA metrics port, "val f1" / "val em" lines.
# Text-generation LoRA (shakespeare) is Q8b. Shared settings: _p3_ft.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
P3_METHOD=lora
SCN_CONFIG=$P3_SCN_DIR/ft/qa_gpt2_squad_subset.yaml
SCN_NOTE="P3 Q8: LoRA QA, SQuAD subset 2000/400, ADAPTATION_METHOD=lora"
scn_prepare() { p3_link_squad_subset; }
scn_check() {
    local ok=1 msg=""
    if grep -qs "qa_span_metrics" "$WT/client/train.py" "$WT/client/tasks/finetune/evaluation.py"; then
        { grep -aq "| val f1 " "$OUT/logs/client0.log" && grep -aq "| val em " "$OUT/logs/client0.log"; } \
            || { ok=0; msg="client0: no val f1 / val em lines"; }
    fi
    p3_check "$ok" "$msg"
}
