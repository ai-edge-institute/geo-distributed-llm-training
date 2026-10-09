# shellcheck shell=bash
# E8b (P3 gate) - RAVAN on GPT-2 SQuAD question answering; settings in _p3_e8.sh. Check: syncs completed, PS logged "RAVAN aggregation complete".
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e8.sh"
P3_METHOD=ravan
SCN_NOTE="P3 E8b: RAVAN QA, GPT-2, full SQuAD, 2 clients on 2 cards"
scn_check() {
    local n ok=1 msg=""
    n=$(cat "$OUT"/logs/ps*.log 2>/dev/null | grep -ac "RAVAN aggregation complete - new version")
    (( ${n:-0} >= SCN_ROUNDS )) || { ok=0; msg="PS: ${n:-0} RAVAN aggregation lines < $SCN_ROUNDS"; }
    p3_check "$ok" "$msg" "\"ravan_aggregations\": ${n:-0}"
}
