#!/bin/bash

python -m server.parameter_server  --rpc_master_port 4343 \
                            --rpc_num_workers 3 \
                            --sync_interval 10000000
