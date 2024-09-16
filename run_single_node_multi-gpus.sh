export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=0,1
torchrun --standalone --nproc_per_node=$1 train.py \
    --rpc_worker_rank 0 \
    --rpc_master_addr $2 \
    --config config/shakespear_char.yaml

# python train.py \
#     --rpc_worker_rank 0 \
#     --rpc_master_addr $2 \
#     --config config/shakespear_char.yaml