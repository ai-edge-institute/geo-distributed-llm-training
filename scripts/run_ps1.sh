#!/bin/bash

export PS_CLIENT_COMMUNICATION_PORT=4262
export NUM_WORKERS=1
export PS_SYNC_INTERVAL=1

echo "Starting Parameter Server 1..."
echo "PS1: rank 1/2, port $PS_CLIENT_COMMUNICATION_PORT, $NUM_WORKERS worker"
echo "All-reduce sync every $PS_SYNC_INTERVAL client-PS rounds"
echo ""

echo "Starting PS rank 1..."
python -m server.parameter_server \
    --rpc_master_port $PS_CLIENT_COMMUNICATION_PORT \
    --rpc_num_workers $NUM_WORKERS \
    --sync_interval 1200 \
    --ps_rank 1 \
    --num_ps 2 \
    --ps_sync_interval $PS_SYNC_INTERVAL \
    --dist_master_addr 172.31.43.0 \
    --dist_master_port 39500 \
    --log_folder ps_logs_rank1 \
    --payload_compression on \
    --quantization_mode minmax_uint16 \
    --huffman_coding off

echo "PS1 stopped." 