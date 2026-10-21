# shellcheck shell=bash
# Q5 - telemetry: Q2 with --enable_stats_upload on clients and PS against the local InfluxDB
# (localhost:18086), scratch bucket gdlt_refactor_test (created once; GDLT_INFLUX_BUCKET overrides it).
# Contract v2.1 (P5, P7.3; docs/telemetry.md; scenarios/_telemetry.sh): measurement backbone, run tag in
# <out>/run_tag. Check: every contract-v2 client type for both clients, every PS type, all tags present,
# the points of one report on one timestamp, no step-report value resent by an eval or sync report, a gpu
# tag on every gpu_util point; compare.py compares the counts per type|role:rank except the time-driven
# gpu_util.
# History: golden p7-3-<sha>/Q5 (v2.1: event-specific reports change the counts per type) replaces
# refactor-merged/Q5 (v2).
# History: the contract-v1 golden (phase2-done/Q5) counted measurement `pretraining` per `type|Worker N`;
# the baseline did not upload loss_train from single-process clients (fixed in T1.4).
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_CLIENT_ARGS="--enable_stats_upload"
source "$(dirname "${BASH_SOURCE[0]}")/_telemetry.sh"
scn_prepare() { gdlt_link_shakespeare && CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" ensure-bucket; }
scn_launch_env() { tel_launch_env; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task pretrain --method none; }
