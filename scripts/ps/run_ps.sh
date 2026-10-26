#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_ps.sh <num_workers> <sync_seconds> [port] [more parameter-server arguments...]   (port default 4242)
# scripts/ps/run_ps_env.sh takes these settings from environment variables (the container entry point).
# Telemetry (docs/telemetry.md): with GDLT_INFLUX_URL set (or the older VIS_INFLUX_URL; ORG, TOKEN and BUCKET
# from GDLT_INFLUX_* as well) the PS writes its per-round points (--enable_stats_upload, site tag GDLT_SITE);
# GDLT_RUN_NAME, when set, is their run tag (--run_name, the clients' run name). GDLT_RUN_NAME without a URL:
# one 'telemetry off' line on stderr, the PS starts without telemetry. SITE_PYTHON: the interpreter (default python).
STATS_ARGS=()
if [ -n "${GDLT_INFLUX_URL:-${VIS_INFLUX_URL:-}}" ]; then
    STATS_ARGS+=(--enable_stats_upload)
elif [ -n "${GDLT_RUN_NAME:-}" ]; then
    echo "telemetry off: GDLT_INFLUX_URL is not set" >&2
fi
if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS+=(--run_name "$GDLT_RUN_NAME"); fi
exec ${SITE_PYTHON:-python} -m server.parameter_server  --rpc_master_port ${3:-4242} \
                            --rpc_num_workers $1 \
                            --sync_seconds $2 \
                            "${STATS_ARGS[@]}" "${@:4}"
