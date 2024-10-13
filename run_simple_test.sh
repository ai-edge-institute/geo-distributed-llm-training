export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=2,3
torchrun --nproc_per_node=2 -m client.train \
    --config client/config/shakespear_char.yaml \
    --rpc_master_addr 127.0.0.1 \
    --rpc_worker_rank "0"