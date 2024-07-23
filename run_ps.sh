export OMP_NUM_THREADS=4
# export TP_SOCKET_IFNAME=enp1s0f0
python parameter_server.py  --rpc_master_addr localhost \
                            --rpc_master_port 4242 \
                            --rpc_num_workers 2
