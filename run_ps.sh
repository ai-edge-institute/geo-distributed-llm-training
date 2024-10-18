#!/bin/bash

python -m server.parameter_server  --rpc_master_port 4242 \
                            --rpc_num_workers $1 \
                            --sync_interval $2
