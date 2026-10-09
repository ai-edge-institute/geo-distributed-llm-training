# shellcheck shell=bash
# Q9 (P3) - RAVAN text generation (4 heads, rank 8), GPT-2 124M from HF weights, character-level
# shakespeare; 1 PS (CPU) + 2 clients on one card, sync every 25 big steps, 4 rounds. gpu profile.
# Golden ref: p3a-pre-port-harness = 850a6e8 (vis-ravan + cleanup + proto + step-based sync + RAVAN
# target-module fix) + the GDLT_DETERMINISTIC overlay; the RAVAN path is unchanged afterwards, so later
# refs must match it.
# Loss lines: up to 850a6e8 the loss is printed when (iter+1) % log_interval == 0 and iter % 50 == 0;
# from dd455c4 on every log_interval iterations when the YAML sets log_interval, else every 50. The
# YAML therefore leaves log_interval unset (default 1): both sides print steps 0 and 50 (with
# log_interval 50 the old condition never holds and no step is printed). The tensor-wise check of the
# sync checkpoints (versions 0-4) is the precise one.
# Check: syncs completed, PS logged "RAVAN aggregation complete". Shared settings: _p3_ft.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
P3_METHOD=ravan
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_gpt2_shakespeare.yaml
SCN_SYNC_INTERVAL=25
SCN_ROUNDS=4
SCN_NOTE="P3 Q9: RAVAN text-gen, shakespeare_char, ADAPTATION_METHOD=ravan"
scn_prepare() { gdlt_link_shakespeare; }
scn_check() {
    local n ok=1 msg=""
    n=$(cat "$OUT"/logs/ps*.log 2>/dev/null | grep -ac "RAVAN aggregation complete - new version")
    (( ${n:-0} >= SCN_ROUNDS )) || { ok=0; msg="PS: ${n:-0} RAVAN aggregation lines < $SCN_ROUNDS"; }
    p3_check "$ok" "$msg" "\"ravan_aggregations\": ${n:-0}"
}
