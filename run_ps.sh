python parameter_server.py  --rpc_master_port 4242 \
                            --rpc_num_workers $1 \
                            --use_low_precision \
                            --sync_interval $2
