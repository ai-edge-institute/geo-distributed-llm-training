#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Telemetry (docs/telemetry.md): with GDLT_RUN_NAME set the PS writes its per-round points with that run tag
# (the clients need the same tag: --run_name "$GDLT_RUN_NAME"; their YAML run_names differ).
STATS_ARGS=()
if [ -n "${GDLT_RUN_NAME:-}" ]; then STATS_ARGS=(--enable_stats_upload --run_name "$GDLT_RUN_NAME"); fi
python -m server.parameter_server  --rpc_master_port 4343 \
                            --rpc_num_workers 3 \
                            --sync_interval 10000000 \
                            "${STATS_ARGS[@]}"
