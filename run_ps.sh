export OMP_NUM_THREADS=4
python parameter_server.py  --rpc_master_addr localhost \
                            --rpc_master_port 4242 \
                            --rpc_num_workers 2