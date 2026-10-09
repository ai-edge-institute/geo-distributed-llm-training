# shellcheck shell=bash
# E6 - telemetry at E4 scale: E4 with --enable_stats_upload on the three clients and the PS, local stack
# (InfluxDB localhost:18086, scratch bucket gdlt_refactor_test unless GDLT_INFLUX_BUCKET says otherwise).
# Contract v2 (scenarios/_telemetry.sh): run tag in <out>/run_tag (GDLT_RUN_TAG), one site tag per client
# with GDLT_SITES="osu utaustin umich". Check: every contract-v2 type for all three clients and the PS, tags,
# report timestamps; the counts are compared except gpu_util. Rendering the dashboards (`make check` of the
# viz repo, PROJECT=backbone) is a separate step, on a run written to gdlt_backbone.
source "$(dirname "${BASH_SOURCE[0]}")/E4.sh"
SCN_PROFILE=fedavg   # as E4 (inherited; stated here because E6 is compared with E4 runs: compare.py --scenario-alias E6=E4)
SCN_CLIENT_ARGS="--enable_stats_upload"
source "$(dirname "${BASH_SOURCE[0]}")/_telemetry.sh"
scn_prepare() { gdlt_link_owt_gpt openwebtext && CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" ensure-bucket; }
scn_launch_env() { tel_launch_env; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task pretrain --method none; }
