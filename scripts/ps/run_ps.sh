#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

python -m server.parameter_server  --rpc_master_port 4242 \
                            --rpc_num_workers $1 \
                            --sync_interval $2
