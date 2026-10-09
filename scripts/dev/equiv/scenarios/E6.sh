# shellcheck shell=bash
# E6 - telemetry at E4 scale: E4 with --enable_stats_upload to the local stack (InfluxDB localhost:18086,
# scratch bucket gdlt_refactor_test). Check: contract-v1 types for all three clients; the counts are
# compared except gpu_util. Rendering the dashboards (`make check` of the viz repo) is a separate step.
source "$(dirname "${BASH_SOURCE[0]}")/E4.sh"
SCN_PROFILE=fedavg   # as E4 (inherited; stated here because E6 is compared with E4 runs: compare.py --scenario-alias E6=E4)
SCN_CLIENT_ARGS="--enable_stats_upload"
scn_prepare() { gdlt_link_owt_gpt openwebtext && CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" ensure-bucket; }
scn_launch_env() { eval "$(CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" env)"; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS"; }
