#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Telemetry (docs/telemetry.md): with GDLT_INFLUX_URL (or VIS_INFLUX_URL) set the PS writes its per-round points
# (--enable_stats_upload), with the run tag GDLT_RUN_NAME when that is set (the clients need the same tag:
# --run_name "$GDLT_RUN_NAME"; their YAML run_names differ). GDLT_RUN_NAME without a URL: one 'telemetry off'
# line on stderr, the PS starts without telemetry.
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS+=(--enable_stats_upload)
elif [ -n "${GDLT_RUN_NAME:-}" ]; then
    echo "telemetry off: GDLT_INFLUX_URL is not set" >&2
fi
if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi
python -m server.parameter_server  --rpc_master_port 4343 \
                            --rpc_num_workers 3 \
                            --sync_seconds 10000000 \
                            "${STATS_ARGS[@]}"
