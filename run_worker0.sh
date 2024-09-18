export OMP_NUM_THREADS=4
python train.py --local_rank 0 \
                --rpc_master_addr $1 \
                --rpc_master_port 4242 \
                --rpc_num_workers 1 \
                --rpc_worker_rank 0 \
                --config config/shakespear_char.yaml
