export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=0
torchrun --standalone --nproc_per_node=$1 -m client.train \
    --rpc_worker_rank 0 \
    --save_on_sync \
    --rpc_master_addr $2
