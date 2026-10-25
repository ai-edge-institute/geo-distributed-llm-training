# shellcheck shell=bash
# E7T - telemetry variant of E7: E7 (GPT-2 124M, 1 PS + 1 client with torchrun nproc 2 on 2 cards, payload
# compression quant / minmax_uint16, 2 rounds of 8 big steps) with --enable_stats_upload on client and PS (telemetry
# contract v2.1, docs/telemetry.md; settings in _telemetry.sh). Training is E7 unchanged: compare with
# golden/refactor-merged/E7, --profile fsdp --scenario-alias E7T=E7. Check: the contract check (checks.py telemetry)
# with the compression types.
source "$H/scenarios/E7.sh"
eval "e7_launch_env() $(declare -f scn_launch_env | tail -n +2)"
SCN_NOTE="E7T: E7 with telemetry contract v2.1 (--enable_stats_upload on client and PS)"
source "$H/scenarios/_telemetry.sh"
scn_launch_env() { e7_launch_env || return 1; SCN_CLIENT_ARGS+=" --enable_stats_upload"; tel_launch_env; }
scn_check() {
    "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task pretrain --method none \
        --require comp_time_quant,comp_time_encode,comp_payload_sz,comp_overhead_pct,comp_ratio,skew_factor --ps-require comp_ratio
}
