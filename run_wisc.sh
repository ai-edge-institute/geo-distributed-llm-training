#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export E2E3A_INFLUX_URL="http://18.191.233.196:8086"
export E2E3A_INFLUX_ORG="aiedge"
export E2E3A_INFLUX_TOKEN="e2e3a_token"

echo "Starting Client 3 at Wisconsin ..."
python train.py --local_rank 0 \
                --rpc_master_addr 3.19.31.88 \
                --rpc_master_port 4262 \
                --rpc_num_workers 4 \
                --rpc_worker_rank 3 \
                --config config/question_answering.yaml