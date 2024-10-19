export OMP_NUM_THREADS=4
python -m client.train \
                --local_rank 2 \
                --rpc_master_addr $1 \
                --rpc_master_port 4243 \
                --rpc_num_workers 4 \
                --rpc_worker_rank 2 \
                --config config/question_answering.yaml