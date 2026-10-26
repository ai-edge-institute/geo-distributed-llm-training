#!/bin/bash
# The parameter server with its settings from environment variables: the entry point of server.Dockerfile, which
# docker-compose.yml configures this way. Arguments are passed on to the parameter server.
#   RPC_NUM_WORKERS    clients per round (default 1)
#   SYNC_SECONDS       time-based sync interval in seconds, --sync_seconds (default 60; SYNC_INTERVAL is the old name)
#   RPC_MASTER_PORT    port (default 4242)
#   LOG_FOLDER         --log_folder (default: the parameter server's own, runs_ps)
#   USE_LOW_PRECISION  true or 1: --use_low_precision
#   GDLT_INFLUX_*      telemetry on when GDLT_INFLUX_URL is set (ORG, TOKEN, BUCKET too; see scripts/ps/run_ps.sh)
#   GDLT_RUN_NAME      run tag of the PS telemetry (without GDLT_INFLUX_URL: 'telemetry off' on stderr)
#   GDLT_SITE          site tag of the PS telemetry
cd "$(dirname "$(readlink -f "$0")")/../.."   # repo root (the image keeps the repository layout under /app)
ARGS=()
if [ -n "${LOG_FOLDER:-}" ]; then ARGS+=(--log_folder "$LOG_FOLDER"); fi
case "${USE_LOW_PRECISION:-false}" in
    true|True|TRUE|1|yes) ARGS+=(--use_low_precision) ;;
    false|False|FALSE|0|no|"") ;;
    *) echo "error: USE_LOW_PRECISION must be true or false (got '$USE_LOW_PRECISION')" >&2; exit 2 ;;
esac
echo "run_ps_env.sh: ${RPC_NUM_WORKERS:-1} worker(s), sync every ${SYNC_SECONDS:-${SYNC_INTERVAL:-60}} s, port ${RPC_MASTER_PORT:-4242}${ARGS[*]:+, ${ARGS[*]}}"
exec scripts/ps/run_ps.sh "${RPC_NUM_WORKERS:-1}" "${SYNC_SECONDS:-${SYNC_INTERVAL:-60}}" "${RPC_MASTER_PORT:-4242}" "${ARGS[@]}" "$@"
