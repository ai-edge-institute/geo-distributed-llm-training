# shellcheck shell=bash
# E9b (P3 gate) - RAVAN (4 heads, rank 8) on Llama-3.2-1B, text generation; settings in _p3_e9.sh.
# Check: syncs completed, PS logged "RAVAN aggregation complete".
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e9.sh"
P3_METHOD=ravan
SCN_NOTE="P3 E9b: RAVAN text-gen, Llama-3.2-1B, OpenWebText (LLaMA tokens), 2 clients on 2 cards"
scn_check() {
    local n ok=1 msg=""
    n=$(cat "$OUT"/logs/ps*.log 2>/dev/null | grep -ac "RAVAN aggregation complete - new version")
    (( ${n:-0} >= SCN_ROUNDS )) || { ok=0; msg="PS: ${n:-0} RAVAN aggregation lines < $SCN_ROUNDS"; }
    p3_check "$ok" "$msg" "\"ravan_aggregations\": ${n:-0}"
}
