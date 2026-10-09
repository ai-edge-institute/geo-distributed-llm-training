#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

# Start Parameter Server 0
# PS0: rank 0/2, port 60001, 1 worker

echo "Starting Parameter Server 0..."
echo "PS0: rank 0/2, port 60001, 1 worker"
echo "All-reduce sync every 3 client-PS rounds"
echo ""

echo "Starting PS rank 0..."
python -m server.parameter_server \
    --rpc_master_port 60001 \
    --rpc_num_workers 1 \
    --sync_interval 60 \
    --ps_rank 0 \
    --num_ps 2 \
    --ps_sync_interval 3 \
    --dist_master_addr localhost \
    --dist_master_port 39500 \
    --log_folder ps_logs_rank0

echo "PS0 stopped." 