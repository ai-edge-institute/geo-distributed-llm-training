# shellcheck shell=bash
# Q5 - telemetry: Q2 with --enable_stats_upload against the local InfluxDB (localhost:18086), scratch
# bucket gdlt_refactor_test (created once). Check: points per `type` and client in the run window; all
# contract-v1 types for both clients. compare.py compares the counts except the time-driven gpu_util.
# Baseline finding (2026-10-09): `loss_train` is never uploaded by single-process clients (no torchrun):
# train.py sets `lossf = loss` (a tensor) on that path and FluxdbExporter._is_finite() accepts only
# int/float, so report() drops the point. Allowed here so the baseline golden passes; a ref that fixes it
# changes the compared counts and shows up in compare.py (T1.4 / P5).
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_CLIENT_ARGS="--enable_stats_upload"
scn_prepare() { gdlt_link_shakespeare && CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" ensure-bucket; }
scn_launch_env() { eval "$(CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" env)"; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --allow-missing loss_train; }
