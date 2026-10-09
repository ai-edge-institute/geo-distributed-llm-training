# shellcheck shell=bash
# Q5c - telemetry with payload compression: Q5 (Q2 + --enable_stats_upload to the local InfluxDB, bucket
# gdlt_refactor_test) with --payload_compression quant --quantization_mode minmax_uint16 on clients and PS.
# Check: all contract-v1 types for both clients plus the compression types comp_time_quant, comp_time_encode,
# comp_payload_sz, comp_overhead_pct, comp_ratio, skew_factor (reported once a compressed sync has happened).
# No golden of its own (the losses are Q6's); the check is the result.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=feature
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_PS_ARGS="--payload_compression quant --quantization_mode minmax_uint16"
SCN_CLIENT_ARGS="--enable_stats_upload $SCN_PS_ARGS"
SCN_NOTE="Q5 with payload compression quant minmax_uint16: compression telemetry"
scn_prepare() { gdlt_link_shakespeare && CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" ensure-bucket; }
scn_launch_env() { eval "$(CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" env)"; }
scn_check() {
    "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" \
        --require comp_time_quant,comp_time_encode,comp_payload_sz,comp_overhead_pct,comp_ratio,skew_factor
}
