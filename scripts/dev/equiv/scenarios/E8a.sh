# shellcheck shell=bash
# E8a (P3 gate) - LoRA on GPT-2 SQuAD question answering; settings in _p3_e8.sh. Check: syncs completed.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e8.sh"
P3_METHOD=lora
SCN_NOTE="P3 E8a: LoRA QA, GPT-2, full SQuAD, 2 clients on 2 cards"
scn_check() {
    local ok=1 msg=""
    { grep -aq "| val f1 " "$OUT/logs/client0.log" && grep -aq "| val em " "$OUT/logs/client0.log"; } \
        || { ok=0; msg="client0: no val f1 / val em lines"; }
    p3_check "$ok" "$msg"
}
