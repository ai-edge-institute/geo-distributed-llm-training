#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Usage: run_ps.sh <num_workers> <sync_interval_s> [port]   (port default 4242)
python -m server.parameter_server  --rpc_master_port ${3:-4242} \
                            --rpc_num_workers $1 \
                            --sync_interval $2
