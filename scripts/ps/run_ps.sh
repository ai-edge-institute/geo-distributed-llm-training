#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_ps.sh <num_workers> <sync_seconds> [port] [more parameter-server arguments...]   (port default 4242)
# scripts/ps/run_ps_env.sh takes these settings from environment variables (the container entry point).
# Telemetry (docs/telemetry.md): with GDLT_RUN_NAME set (the clients' run name) the PS writes its per-round
# points with that run tag (InfluxDB from GDLT_INFLUX_*, site tag GDLT_SITE). SITE_PYTHON: the interpreter
# (default python).
STATS_ARGS=()
if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS=(--enable_stats_upload --run_name "$GDLT_RUN_NAME"); fi
exec ${SITE_PYTHON:-python} -m server.parameter_server  --rpc_master_port ${3:-4242} \
                            --rpc_num_workers $1 \
                            --sync_seconds $2 \
                            "${STATS_ARGS[@]}" "${@:4}"
